import re

from phoenix.ingestion.disclosures import PUBLISHER, archive_prefix
from phoenix.ingestion.business import INDEX, TECH, LSE, business_records
from phoenix.ingestion.feeds import WIRE, WIRE_BRIEF, WIRE_NAMES, WIRE_URL
from phoenix.ingestion.senate import NVDA_RELEASES, SENATE


def eligible_ids(conn, symbol: str, exchange: str) -> frozenset[int]:
    rows = conn.execute(
        """
        SELECT a.id, a.url, a.publisher FROM public.articles a
        JOIN public.article_tickers x ON x.article_id = a.id
        JOIN public.tickers t ON t.id = x.ticker_id
        WHERE t.symbol = %s AND t.exchange = %s AND t.is_active AND a.publisher = ANY(%s)
        ORDER BY a.published_at DESC NULLS LAST, a.id DESC LIMIT 100
    """,
        (symbol, exchange, [PUBLISHER, WIRE, WIRE_BRIEF, SENATE, TECH, LSE, INDEX]),
    ).fetchall()
    reviewed = {
        (r["publisher"], r["url"])
        for ticker, r in business_records()
        if ticker == symbol
    }
    prefix = re.escape(archive_prefix(symbol))
    sec_url = prefix + r"\d{18}/(?:xslFormNPORT-P_\w+/)?[\w-]+\.(?:html?|xml)"
    return frozenset(
        key
        for key, url, publisher in rows
        if (
            (publisher == PUBLISHER and re.fullmatch(sec_url, url))
            or (
                publisher in (WIRE, WIRE_BRIEF)
                and symbol in WIRE_NAMES
                and re.fullmatch(WIRE_URL, url)
            )
            or (publisher == SENATE and symbol == "NVDA" and url in NVDA_RELEASES)
            or (publisher, url) in reviewed
        )
    )
