from urllib.parse import urlsplit


def _required_text(row: dict, field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {field}")
    return value


def build_evidence(results: list[dict]) -> list[dict]:
    evidence = []
    seen = set()
    for row in results:
        source_id = row.get("article_id")
        if type(source_id) is not int or source_id <= 0 or source_id in seen:
            raise ValueError("Expected a unique positive article ID")
        seen.add(source_id)
        url = _required_text(row, "url")
        parts = urlsplit(url)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.port == 0
            or "\\" in url
            or any(c.isspace() or not c.isprintable() for c in url)
        ):
            raise ValueError("Invalid source URL")
        evidence.append({
            "source_id": source_id,
            "headline": _required_text(row, "headline"),
            "publisher": _required_text(row, "publisher"),
            "url": url,
            "published_at": row.get("published_at"),
            "evidence_type": "headline",
            "rrf_score": row["rrf_score"],
        })
    return evidence


def validate_citations(citations: list[int], evidence: list[dict]) -> bool:
    if not isinstance(citations, list) or not citations:
        return False
    available = {item["source_id"] for item in evidence}
    return all(type(source_id) is int and source_id in available for source_id in citations)


def resolve_citations(citations: list[int], evidence: list[dict]) -> list[dict]:
    if not validate_citations(citations, evidence):
        raise ValueError("Citations must reference at least one retrieved source and no unknown IDs")
    by_id = {item["source_id"]: item for item in evidence}
    return [by_id[source_id].copy() for source_id in dict.fromkeys(citations)]
