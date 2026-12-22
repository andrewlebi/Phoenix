import os
from contextlib import contextmanager
from functools import wraps
from typing import Callable, Iterator, ParamSpec, TypedDict

import psycopg

from phoenix.agents.state import AgentStatus
from phoenix.database.connection import connect


class ToolResult(TypedDict):
    status: AgentStatus
    data: dict
    sources: list[dict]
    error: str | None


def result(
    status: AgentStatus, data: dict | None = None, sources: list[dict] | None = None,
    error: str | None = None,
) -> ToolResult:
    return ToolResult(status=status, data=data or {}, sources=sources or [], error=error)


P = ParamSpec("P")


class InvalidInput(ValueError):
    pass


def safe_tool(function: Callable[P, ToolResult]) -> Callable[P, ToolResult]:
    @wraps(function)
    def run(*args: P.args, **kwargs: P.kwargs) -> ToolResult:
        try:
            return function(*args, **kwargs)
        except InvalidInput as exc:
            return result("error", error=str(exc))
        except Exception:
            return result("error", error="The tool could not retrieve or process its data.")

    return run


def text(value: str, maximum: int = 500) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise InvalidInput(f"Expected nonempty text up to {maximum} characters.")
    return value.strip()


def check_limit(limit: int) -> None:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise InvalidInput("Limit must be an integer between 1 and 100.")


@contextmanager
def reader() -> Iterator[psycopg.Connection]:
    target = os.getenv("PHOENIX_DATABASE", "local")
    if target not in ("local", "supabase"):
        raise ValueError("PHOENIX_DATABASE must be local or supabase")
    with connect("reader", local=target == "local") as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        if target == "supabase":
            conn.execute("SET LOCAL search_path = pg_catalog, extensions, public")
        yield conn
