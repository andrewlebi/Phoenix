from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = {"fbclid", "gclid"}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Expected a string")
    cleaned = " ".join(text.split())
    if not cleaned:
        raise ValueError("Text must not be empty")
    return cleaned


def normalize_url(url: str) -> str:
    if not isinstance(url, str):
        raise ValueError("Expected a URL string")
    url = url.strip()
    if any(char.isspace() for char in url):
        raise ValueError("URL contains whitespace")

    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("Expected an HTTP or HTTPS URL with a hostname")
    if parts.port == 0:
        raise ValueError("Invalid URL port")

    parameters = parse_qsl(parts.query, keep_blank_values=True, errors="strict")
    filtered = []
    for name, value in parameters:
        key = name.lower()
        if not key.startswith("utm_") and key not in TRACKING_PARAMS:
            filtered.append((name, value))

    query = urlencode(filtered)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))


def parse_timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty ISO 8601 timestamp")
    timestamp = datetime.fromisoformat(value.strip())
    if timestamp.tzinfo is None:
        raise ValueError("Publication timestamp must include a timezone")
    return timestamp.astimezone(timezone.utc)


def clean_article(article: dict) -> dict:
    if not isinstance(article, dict):
        raise ValueError("Expected an article dictionary")
    return {
        "headline": clean_text(article.get("headline")),
        "url": normalize_url(article.get("url")),
        "publisher": clean_text(article.get("publisher")),
        "published_at": parse_timestamp(article.get("published_at")),
    }


if __name__ == "__main__":
    from pprint import pprint

    article = {
        "headline": "  NVIDIA   revenue increases 15% ",
        "url": "https://example.com/news?id=123&utm_source=twitter",
        "publisher": "  Example News  ",
        "published_at": "2026-12-17T10:31:09-05:00",
    }
    pprint(clean_article(article))
