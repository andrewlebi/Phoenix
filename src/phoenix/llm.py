import json
import os
from typing import Literal, TypedDict

import httpx

from phoenix.safety.monitoring import span
from phoenix.safety.rate_limits import RateLimits
from phoenix.safety.validation import ANSWER_SCHEMA


LIMITS = RateLimits()
MAX_OUTPUT = 1536
Provider = Literal["gemini", "groq"]
Status = Literal[
    "success", "rate_limited", "timeout", "blocked", "invalid_response",
    "unavailable", "configuration_error", "invalid_request",
]

MODELS = {"gemini": "gemini-3.5-flash-lite", "groq": "openai/gpt-oss-120b"}
MODES: dict[str, tuple[Provider, ...]] = {
    "development": ("gemini", "groq"),
    "public": ("groq",),
}
ERRORS = {
    "rate_limited": "Generation quota reached.",
    "timeout": "Generation timed out.",
    "blocked": "Generation was blocked.",
    "invalid_response": "No complete response was returned.",
    "unavailable": "Generation is temporarily unavailable.",
    "configuration_error": "Check provider configuration.",
    "invalid_request": "The request could not be processed.",
}


class LLMResult(TypedDict):
    status: Status
    provider: Provider | None
    model: str | None
    content: str | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    error: str | None


def _tokens(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _result(
    status: Status, provider: Provider | None = None, content: str | None = None,
    usage: dict | None = None,
) -> LLMResult:
    counts = usage if isinstance(usage, dict) else {}
    if provider == "gemini":
        inputs, outputs = "promptTokenCount", "candidatesTokenCount"
    else:
        inputs, outputs = "prompt_tokens", "completion_tokens"
    return LLMResult(
        status=status, provider=provider, model=MODELS[provider] if provider else None,
        content=content, input_tokens=_tokens(counts.get(inputs)),
        output_tokens=_tokens(counts.get(outputs)), total_tokens=None, error=ERRORS.get(status),
    )


def _parse(provider: Provider, data: dict) -> LLMResult:
    if provider == "gemini":
        usage = data.get("usageMetadata")
        if data.get("promptFeedback", {}).get("blockReason"):
            return _result("blocked", provider, usage=usage)
        candidate = data["candidates"][0]
        reason = candidate.get("finishReason")
        if reason in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION"):
            return _result("blocked", provider, usage=usage)
        if reason != "STOP":
            return _result("invalid_response", provider, usage=usage)
        content = "".join(
            part["text"] for part in candidate["content"]["parts"] if not part.get("thought")
        )
    else:
        usage = data.get("usage")
        choice = data["choices"][0]
        if choice.get("finish_reason") == "content_filter" or choice.get("message", {}).get("refusal"):
            return _result("blocked", provider, usage=usage)
        if choice.get("finish_reason") != "stop":
            return _result("invalid_response", provider, usage=usage)
        content = choice["message"]["content"]

    if not isinstance(content, str) or not content.strip():
        return _result("invalid_response", provider, usage=usage)
    return _result("success", provider, content.strip(), usage)


def _request(provider: Provider, url: str, payload: dict) -> LLMResult:
    key = os.getenv(f"{provider.upper()}_API_KEY", "").strip()
    if not key or not key.isascii() or not key.isprintable():
        return _result("configuration_error", provider)
    headers = {"x-goog-api-key": key} if provider == "gemini" else {"Authorization": f"Bearer {key}"}
    payload_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    reservation = LIMITS.reserve(provider, (payload_bytes + 2) // 3 + MAX_OUTPUT)
    if reservation is None:
        return _result("rate_limited", provider)
    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=20, follow_redirects=False)
    except httpx.TimeoutException:
        return _result("timeout", provider)
    except httpx.NetworkError:
        return _result("unavailable", provider)
    except httpx.RequestError:
        return _result("invalid_request", provider)

    code = response.status_code
    if code == 429:
        LIMITS.cooldown(provider, response.headers.get("retry-after"))
        return _result("rate_limited", provider)
    if code in (408, 504):
        return _result("timeout", provider)
    if code in (500, 502, 503):
        return _result("unavailable", provider)
    if code in (401, 403, 404):
        return _result("configuration_error", provider)
    if code != 200:
        return _result("invalid_request", provider)
    try:
        data = response.json()
        result = _parse(provider, data)
        if provider == "gemini":
            total = _tokens((data.get("usageMetadata") or {}).get("totalTokenCount"))
        else:
            total = _tokens((data.get("usage") or {}).get("total_tokens"))
        inputs, outputs = result["input_tokens"], result["output_tokens"]
        if inputs is not None and outputs is not None:
            total = max(total or 0, inputs + outputs)
        if total:
            result["total_tokens"] = total
            LIMITS.reconcile(reservation, total)
        return result
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return _result("invalid_response", provider)


def _call_gemini(system_prompt: str, user_prompt: str) -> LLMResult:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODELS['gemini']}:generateContent"
    return _request("gemini", url, {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "maxOutputTokens": MAX_OUTPUT,
            "responseMimeType": "application/json",
            "responseJsonSchema": ANSWER_SCHEMA,
        },
    })


def _call_groq(system_prompt: str, user_prompt: str) -> LLMResult:
    return _request("groq", "https://api.groq.com/openai/v1/chat/completions", {
        "model": MODELS["groq"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_completion_tokens": MAX_OUTPUT,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "phoenix_answer", "strict": True, "schema": ANSWER_SCHEMA},
        },
        "reasoning_effort": "low",
        "include_reasoning": False,
    })


def _generate_response(
    system_prompt: str, user_prompt: str, *, eligible: tuple[Provider, ...] = ("gemini", "groq"),
    session_id: str = "default",
) -> LLMResult:
    """Return a draft for validation. Pass only providers authorized for this evidence."""
    if any(not isinstance(p, str) or not p.strip() for p in (system_prompt, user_prompt)):
        return _result("invalid_request")
    providers = MODES.get(os.getenv("PHOENIX_MODE", ""))
    if not providers:
        return _result("configuration_error")
    if not any(provider in eligible for provider in providers):
        return _result("blocked")
    if not LIMITS.admit(session_id):
        return _result("rate_limited")
    result = _result("blocked")
    for provider in providers:
        if provider not in eligible:
            continue
        call = _call_gemini if provider == "gemini" else _call_groq
        with span(provider) as attempt:
            result = call(system_prompt, user_prompt)
            for key in ("status", "model", "input_tokens", "output_tokens", "total_tokens"):
                attempt[key] = result.get(key)
        if result["status"] not in ("timeout", "rate_limited", "unavailable"):
            break
    return result


def generate_response(
    system_prompt: str, user_prompt: str, *, eligible: tuple[Provider, ...] = ("gemini", "groq"),
    session_id: str = "default",
) -> LLMResult:
    with span("generation") as timing:
        result = _generate_response(system_prompt, user_prompt, eligible=eligible, session_id=session_id)
        timing["status"] = result["status"]
        return result
