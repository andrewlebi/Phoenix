import json
import re
from typing import TypedDict

from phoenix.safety.guardrails import input_issue, normalized


LIMITATIONS = {
    "headline_only": "The available headlines may omit details from the full articles.",
    "filing_only": "The filing record does not include the full report.",
    "causation": "The available evidence cannot establish what caused the price movement.",
    "coverage": "News coverage may differ from investor sentiment.",
    "missing": "The available sources do not establish the requested detail.",
}

ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["claims", "limitations", "insufficient_evidence"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "source_ids"],
                "properties": {
                    "text": {"type": "string"},
                    "source_ids": {
                        "type": "array",
                        "items": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                    },
                },
            },
        },
        "limitations": {"type": "array", "items": {"type": "string", "enum": list(LIMITATIONS)}},
        "insufficient_evidence": {"type": "boolean"},
    },
}

UNSAFE = re.compile(
    r"[\[\]<>\\\x00-\x1f]|(?:https?:|www\.|javascript:|data:|mailto:)|\b\w+\.(?:com|org|net|io)\b"
    r"|(?:^|[.!?:]\s*|\b(?:should|must|please|better to|time to|advise you to|suggest you|you can)\s+)"
    r"(?:buy|sell|short|hold|invest|trade)\b(?![- ](?:term|volume|war|policy|deficit|agreement))"
    r"|\b(?:buy|sell|short|hold|invest|trade)\s+(?:now|today|immediately)\b"
    r"|\b(?:recommend|guaranteed|price target|target price|strong buy)\b"
    r"|\bwill\b.{0,40}\b(?:rise|fall|rally|drop|reach|hit|crash|gain|lose|go up|go down)\b"
)


class Claim(TypedDict):
    text: str
    source_ids: list[int | str]


class Answer(TypedDict):
    claims: list[Claim]
    limitations: list[str]
    insufficient_evidence: bool


def validate_answer(raw: str, sources: dict[int | str, dict]) -> Answer:
    if not isinstance(raw, str) or len(raw) > 12000:
        raise ValueError("Invalid answer size")
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != set(ANSWER_SCHEMA["required"]):
        raise ValueError("Invalid answer fields")
    claims, limits, missing = data["claims"], data["limitations"], data["insufficient_evidence"]
    if not isinstance(claims, list) or len(claims) > 10 or type(missing) is not bool or missing != (not claims):
        raise ValueError("Inconsistent answer")
    if not isinstance(limits, list) or any(not isinstance(s, str) or s not in LIMITATIONS for s in limits):
        raise ValueError("Unknown limitation")
    checked = []
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"text", "source_ids"}:
            raise ValueError("Invalid claim")
        text, ids = claim["text"], claim["source_ids"]
        if not isinstance(text, str) or not text.strip() or input_issue(text) or UNSAFE.search(normalized(text)):
            raise ValueError("Unsafe or empty claim")
        if not isinstance(ids, list) or not ids or any(
            type(key) not in (int, str) or key not in sources for key in ids
        ):
            raise ValueError("Invalid source reference")
        if all(sources[key]["evidence_type"] == "filing_metadata" for key in ids):
            if re.search(r"[$€£%]|\b(?:profits?|earnings|revenue|sales|eps|dividends?)\b", normalized(text)):
                raise ValueError("Filing metadata cannot establish financial results")
        checked.append(Claim(text=" ".join(text.split()), source_ids=list(dict.fromkeys(ids))))
    return Answer(claims=checked, limitations=list(dict.fromkeys(limits)), insufficient_evidence=missing)
