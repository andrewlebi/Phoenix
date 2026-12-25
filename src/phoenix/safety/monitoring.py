"""Opt-in, metadata-only Phoenix traces. Never serialize graph state or exceptions."""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import datetime, timezone
from random import random
from threading import BoundedSemaphore, Lock
from time import monotonic
from uuid import uuid4

import httpx
from langsmith import tracing_context


_NAMES = frozenset("""
    request supervisor market events sentiment outlook explainer generation gemini groq validation
    search_company_news search_world_events search_sec_filings get_upcoming_events
    search_financial_glossary get_market_context get_news_sentiment get_news_coverage
    get_top_stories recent_report
""".split())
_STATUS = frozenset("""
    success error blocked timeout unavailable configuration_error invalid_request invalid_response
    rate_limited no_results insufficient_evidence routed ignored clarify unsupported partial
""".split())
_parent = ContextVar("phoenix_parent", default=None)
_runs = ContextVar("phoenix_runs", default=None)
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phoenix-monitor")
_slots = BoundedSemaphore(3)
_lock = Lock()
_sent: deque[float] = deque()


def _sample() -> bool:
    if os.getenv("PHOENIX_TRACE_ENABLED") != "1":
        return False
    try:
        rate = float(os.getenv("PHOENIX_TRACE_SAMPLE", "0.1"))
        cap = min(30, int(os.getenv("PHOENIX_TRACE_DAILY", "10")))
    except ValueError:
        return False
    if not 0 <= random() < rate <= 1 or not os.getenv("PHOENIX_LANGSMITH_API_KEY"):
        return False
    with _lock:
        now = monotonic()
        while _sent and _sent[0] <= now - 86400:
            _sent.popleft()
        if len(_sent) >= cap:
            return False
        _sent.append(now)
        return True


def _send(runs: list[dict]) -> None:
    try:
        headers = {"x-api-key": os.environ["PHOENIX_LANGSMITH_API_KEY"]}
        with httpx.Client(headers=headers, timeout=2, follow_redirects=False, trust_env=False) as client:
            for run in runs:
                response = client.post("https://api.smith.langchain.com/runs", json=run)
                if not response.is_success:
                    break
    except Exception:
        # Provider errors can contain confidential headers or request details.
        pass
    finally:
        _slots.release()


def _submit(runs: list[dict]) -> None:
    if _slots.acquire(blocking=False):
        try:
            _pool.submit(_send, runs)
        except Exception:
            _slots.release()


def _metadata(fields: dict) -> dict:
    status = fields.get("status", "success")
    result = {"status": status if status in _STATUS else "error"}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        value = fields.get(key)
        if type(value) is int and 0 <= value < 10**9:
            result[key] = value
    if fields.get("model") in ("gemini-3.5-flash-lite", "openai/gpt-oss-120b"):
        result["model"] = fields["model"]
    ids = fields.get("article_ids", [])
    if ids:
        result["article_ids"] = [i for i in ids if type(i) is int and 0 < i < 2**63][:30]
    return result


@contextmanager
def span(name: str):
    runs = _runs.get()
    fields = {}
    if runs is None or name not in _NAMES:
        yield fields
        return
    start = datetime.now(timezone.utc)
    clock = monotonic()
    uid = str(uuid4())
    parent = _parent.get()
    order = start.strftime("%Y%m%dT%H%M%S%fZ") + uid
    run = dict(id=uid, name=name, session_name="Phoenix", run_type="chain", inputs={},
               start_time=start.isoformat(), trace_id=parent["trace_id"] if parent else uid,
               dotted_order=parent["dotted_order"] + "." + order if parent else order)
    if parent:
        run["parent_run_id"] = parent["id"]
    runs.append(run)
    token = _parent.set(run)
    try:
        yield fields
    except Exception:
        fields["status"] = "error"
        raise
    finally:
        _parent.reset(token)
        run["end_time"] = datetime.now(timezone.utc).isoformat()
        run["outputs"] = {"status": "error"}
        with suppress(Exception):
            run["outputs"] = dict(_metadata(fields), latency_ms=round((monotonic() - clock) * 1000))


@contextmanager
def trace_request():
    # Disable automatic LangGraph callbacks even when ambient tracing is enabled.
    with tracing_context(enabled=False):
        runs = None
        with suppress(Exception):
            if _sample():
                runs = []
        token = _runs.set(runs)
        try:
            with span("request") as fields:
                yield fields
        finally:
            _runs.reset(token)
            if runs:
                with suppress(Exception):
                    if runs[0]["outputs"]["status"] == "success" and any(
                        run["outputs"]["status"] in {"error", "timeout", "unavailable", "rate_limited",
                                                     "invalid_response", "configuration_error", "blocked"}
                        for run in runs[1:]
                    ):
                        runs[0]["outputs"]["status"] = "partial"
                    _submit(runs)
