from statistics import fmean

from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from phoenix.retrieval.clustering import Article, cluster_articles
from phoenix.retrieval.embeddings import MODEL_NAME as EMBEDDING_MODEL
from phoenix.retrieval.evidence import build_evidence
from phoenix.tools._common import ToolResult, check_limit, reader, result, safe_tool, text


SENTIMENT_MODEL = "ProsusAI/finbert"
ARTICLE_LIMIT = 100
RECENT_LIMIT = 30


def tone_label(score: float) -> str:
    return "Positive" if score > .05 else "Negative" if score < -.05 else "Neutral"


def score_text(score: float) -> str:
    for places in (2, 3, 4):
        rounded = round(score, places)
        if tone_label(rounded) == tone_label(score):
            return f"{rounded or 0:+.{places}f}"
    return str(score)


def _load_articles(symbol: str, exchange: str, approved: frozenset[int] | None = None) -> list[dict]:
    with reader() as conn:
        register_vector(conn)
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT a.id AS article_id, a.headline, a.url, a.publisher, a.published_at,
                       a.event_label, a.event_model, a.event_confidence,
                       CASE WHEN a.embedding_model = %s THEN a.embedding END AS embedding,
                       CASE WHEN a.sentiment_model = %s THEN a.sentiment_score END AS score
                FROM public.articles a
                JOIN public.article_tickers link ON link.article_id = a.id
                JOIN public.tickers t ON t.id = link.ticker_id
                WHERE t.symbol = %s AND t.exchange = %s
                  AND (%s OR a.id = ANY(%s::bigint[]))
                ORDER BY a.published_at DESC NULLS LAST, a.id DESC
                LIMIT %s
                """,
                (EMBEDDING_MODEL, SENTIMENT_MODEL, symbol, exchange,
                 approved is None, sorted(approved or ()), ARTICLE_LIMIT),
            )
            rows = cursor.fetchall()
    for row in rows:
        if row["embedding"] is not None:
            row["embedding"] = row["embedding"].to_numpy()
    return rows


def _summarize(rows: list[dict]) -> tuple[dict, list[dict]]:
    indexed = {row["article_id"]: row for row in rows}
    articles = [
        Article(row["article_id"], row["published_at"], row["embedding"])
        for row in rows if row["embedding"] is not None
    ]
    stories = []
    for group in cluster_articles(articles):
        members = [indexed[article.id] for article in group]
        scores = [row["score"] for row in members if row["score"] is not None]
        stories.append({
            "headline": members[0]["headline"],
            "source_ids": [article.id for article in group],
            "publisher_count": len({row["publisher"] for row in members}),
            "score": fmean(scores) if scores else None,
        })

    scores = [story["score"] for story in stories if story["score"] is not None]
    coverage = {
        "article_count": len(rows),
        "article_limit": ARTICLE_LIMIT,
        "publisher_count": len({row["publisher"] for row in rows}),
        "scored_articles": sum(row["score"] is not None for row in rows),
        "ungrouped_articles": len(rows) - len(articles),
        "story_count": len(stories),
        "scored_stories": len(scores),
        "sentiment_score": fmean(scores) if scores else None,
    }
    return coverage, stories


def _report(
    symbol: str, exchange: str, *, require_score: bool = False, limit: int | None = None,
    approved: frozenset[int] | None = None,
) -> ToolResult:
    symbol, exchange = text(symbol, 24).upper(), text(exchange, 64)
    if approved is None:
        rows = _load_articles(symbol, exchange)
    else:
        rows = _load_articles(symbol, exchange, approved)[:RECENT_LIMIT]
    return sample_report(symbol, exchange, rows, recent=approved is not None,
                         require_score=require_score, limit=limit)


def sample_report(symbol: str, exchange: str, rows: list[dict], *, recent: bool = True,
                  require_score: bool = False, limit: int | None = None) -> ToolResult:
    coverage, stories = _summarize(rows)
    if recent:
        coverage["article_limit"] = RECENT_LIMIT
        coverage["story_scores"] = [
            (s["score"], s["source_ids"]) for s in stories if s["score"] is not None
        ]
    data = {"symbol": symbol, "exchange": exchange, **coverage}
    if not rows:
        return result("no_results", data)
    status = "success"
    if require_score:
        data["stories"] = stories
        if not coverage["scored_stories"]:
            status = "insufficient_evidence"
            data["reason"] = "No grouped stories with usable sentiment scores."
    if limit is not None:
        stories.sort(key=lambda story: (
            -story["publisher_count"], -len(story["source_ids"]), story["source_ids"][0]
        ))
        data = {"symbol": symbol, "exchange": exchange, "stories": stories[:limit],
                "ungrouped_articles": coverage["ungrouped_articles"]}
        ids = {i for story in data["stories"] for i in story["source_ids"]}
        rows = [row for row in rows if row["article_id"] in ids]
        if not stories:
            status = "insufficient_evidence"
            data["reason"] = "No compatible headline embeddings."
    sources = build_evidence([dict(row, rrf_score=None) for row in rows])
    return result(status, data, sources)


@safe_tool
def recent_report(symbol: str, exchange: str, approved: frozenset[int]) -> ToolResult:
    return _report(symbol, exchange, approved=approved)


@safe_tool
def get_news_sentiment(symbol: str, exchange: str) -> ToolResult:
    return _report(symbol, exchange, require_score=True)


@safe_tool
def get_news_coverage(symbol: str, exchange: str) -> ToolResult:
    return _report(symbol, exchange)


@safe_tool
def get_top_stories(symbol: str, exchange: str, limit: int = 5) -> ToolResult:
    check_limit(limit)
    return _report(symbol, exchange, limit=limit)
