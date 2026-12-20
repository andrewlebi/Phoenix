import psycopg

from phoenix.retrieval.lexical import lexical_search
from phoenix.retrieval.semantic import semantic_search


def _validate_limit(limit: int) -> None:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Limit must be an integer between 1 and 100")


def reciprocal_rank_fusion(
    lexical_results: list[dict],
    semantic_results: list[dict],
    k: int = 60,
    limit: int = 5,
) -> list[dict]:
    _validate_limit(limit)
    if type(k) is not int or k <= 0:
        raise ValueError("RRF constant must be a positive integer")

    combined: dict[int, dict] = {}
    for rank_field, rows in (("lexical_rank", lexical_results), ("semantic_rank", semantic_results)):
        for rank, row in enumerate(rows, start=1):
            article_id = row["article_id"]
            if article_id not in combined:
                combined[article_id] = {
                    **row,
                    "lexical_rank": None,
                    "semantic_rank": None,
                    "rrf_score": 0.0,
                }
            result = combined[article_id]
            if result[rank_field] is not None:
                continue
            if "similarity" in row:
                result["similarity"] = row["similarity"]
            result[rank_field] = rank
            result["rrf_score"] += 1 / (k + rank)

    ranked = sorted(combined.values(), key=lambda r: (-r["rrf_score"], r["article_id"]))
    return ranked[:limit]


def hybrid_search(
    conn: psycopg.Connection,
    query: str,
    symbol: str,
    exchange: str,
    limit: int = 5,
) -> list[dict]:
    _validate_limit(limit)
    candidate_limit = min(2 * limit, 100)
    semantic = semantic_search(conn, query, symbol, exchange, candidate_limit)
    lexical = lexical_search(conn, query, symbol, exchange, candidate_limit)
    return reciprocal_rank_fusion(lexical, semantic, limit=limit)
