import re
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree


FED_FEED = "https://www.federalreserve.gov/feeds/press_all.xml"
FED_SCORES = Path(__file__).resolve().parents[1] / "ui" / "fed_scores.json"
WIRE_URL = r"https://capitaldatawire\.com/stories/[a-z0-9-]+/?"
WIRE = "Capital Data Wire"
WIRE_BRIEF = "Phoenix · Capital Data Wire"
WIRE_NAMES = {"NVDA": "Nvidia", "AAPL": "Apple", "MSFT": "Microsoft", "JPM": "JPMorgan"}
WIRE_BRIEFS = {
    "sarofim-co-s-13f-portfolio-valued-at-42-81b-for-q3-2026":
        "Apple, Microsoft and NVIDIA rank among Sarofim’s five largest reported holdings in Q3 2026",
    "rbc-s-13f-shows-663-81b-in-us-stocks-for-q3-2026":
        "Apple, NVIDIA and Microsoft lead Royal Bank of Canada’s reported Q3 2026 holdings",
    "dodge-cox-s-q3-2026-13f-shows-186-55b-value-portfolio-led-by-johnson-controls-sc":
        "Microsoft ranks third among Dodge & Cox’s reported positions for Q3 2026",
    "nasdaq-composite-falls-5-28-in-a-session-monthly-slide-tops-13":
        "Capital Data Wire reports a decline in NVIDIA shares during a Nasdaq sell-off",
}


def _channel(data: bytes) -> ElementTree.Element:
    if len(data) > 1_000_000 or b"<!DOCTYPE" in data.upper():
        raise ValueError("Unexpected feed format")
    channel = ElementTree.fromstring(data.decode("utf-8-sig")).find("./channel")
    if channel is None:
        raise ValueError("Missing RSS channel")
    return channel


def wire_records(symbol: str, data: bytes) -> list[dict]:
    name = WIRE_NAMES[symbol]
    records = {}
    for item in _channel(data).findall("item"):
        url = item.findtext("link", "").strip().rstrip("/")
        if not re.fullmatch(WIRE_URL, url):
            continue
        original = " ".join(item.findtext("title", "").split())
        brief = WIRE_BRIEFS.get(url.rsplit("/", 1)[1])
        headline = brief or original
        if not original or not re.search(rf"\b(?:{name}|{symbol})\b", headline, re.I):
            continue
        try:
            when = parsedate_to_datetime(item.findtext("pubDate", ""))
        except (ValueError, TypeError, OverflowError):
            continue
        if when.tzinfo is None:
            continue
        records[url] = {"url": url, "headline": headline, "publisher": WIRE_BRIEF if brief else WIRE,
                        "published_at": when.astimezone(timezone.utc)}
    return sorted(records.values(), key=lambda r: r["published_at"], reverse=True)[:10]


def parse_releases(data: bytes, *, tech: bool = False, wire: bool = False) -> list[tuple[date, str, str]]:
    releases = {}
    pattern = r"https://www\.federalreserve\.gov/newsevents/pressreleases/[a-zA-Z0-9_-]+\.htm"
    if tech:
        pattern = r"https://techcrunch\.com/\d{4}/\d{2}/\d{2}/[\w-]+/"
    elif wire:
        pattern = WIRE_URL
    channel = _channel(data)
    for item in channel.findall("item"):
        url = item.findtext("link", "").strip()
        title = " ".join(item.findtext("title", "").split())
        if not title or not re.fullmatch(pattern, url):
            continue
        try:
            day = parsedate_to_datetime(item.findtext("pubDate", "")).date()
        except (TypeError, ValueError, OverflowError):
            match = re.search(r"(\d{8})[a-z]?\.htm$", url)
            if not match:
                continue
            day = datetime.strptime(match[1], "%Y%m%d").date()
        releases[url] = (day, title, url)
    if not releases and not (wire and channel.find("item") is None):
        raise ValueError("No dated releases")
    return sorted(releases.values(), reverse=True)[:5]
