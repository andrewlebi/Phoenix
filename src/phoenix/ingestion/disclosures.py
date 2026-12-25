import re
from datetime import datetime, timezone

from phoenix.ingestion.sec import COMPANY_CIKS


CIKS = {**COMPANY_CIKS, "SPY": "0000884394", "QQQ": "0001067839"}
PUBLISHER = "Phoenix · SEC EDGAR"
EXCHANGES = dict.fromkeys(CIKS, "NASDAQ") | {"JPM": "NYSE", "SPY": "NYSE Arca"}

BRIEFS = {
    "0001045810-26-000100": "NVIDIA committee approves changes to executive compensation",
    "0001045810-26-000090": "NVIDIA reinstates Jensen Huang as president, CEO and director on November 22",
    "0001045810-26-000088": "NVIDIA announces financial results for the quarter ended October 25",
    "0001045810-26-000082": "NVIDIA board accepts Jensen Huang’s November 11 resignation as CEO",
    "0001045810-26-000078": "NVIDIA signs agreement to acquire Hugging Face",
    "0001193125-26-492053": "Microsoft reports voting results from its December 8 annual shareholder meeting",
    "0001193125-26-448357": "Microsoft director Emma Walmsley decides against seeking re-election",
    "0001193125-26-447173": "Microsoft discloses underwriting agreement for a debt offering",
    "0001193125-26-436149": "Microsoft revises prior segment figures to reflect a new reporting structure",
    "0001193125-26-436122": "Microsoft announces quarterly results for the three months ended September 30",
    "0001140361-26-042798": "Apple completes sale of fixed and floating rate notes",
    "0000320193-26-000024": "Apple announces results for its fiscal fourth quarter ended September 26",
    "0000320193-26-000018": "Apple announces results for its fiscal third quarter ended June 27",
    "0001193125-26-497514": "JPMorgan Chase completes a $3 billion subordinated debt offering due in 2037",
    "0000019617-26-000424": "JPMorgan Chase elects Paul Ryan to its board and appoints him to the risk committee",
    "0000019617-26-000407": "JPMorgan Chase names Bregje de Best to succeed Jeremy Barnum as CFO after first-quarter 2027 reporting",
    "0001193125-26-426704": "JPMorgan Chase closes debt offerings with maturities in 2030 and 2037",
    "0001628280-26-065616": "JPMorgan Chase presents third-quarter 2026 earnings to investors",
    "0001193125-26-480231": "SPY reports a 15.60% total return at net asset value for the year ended September 2026 versus 15.74% for its index",
    "0001193125-26-488043": "QQQ annual report shows a one-year NAV return of 23.74% versus 24.00% for the Nasdaq-100",
    "0001193125-26-250483": "QQQ reports $940.9 million in net investment income for the six months ended March 2026",
}
REPORTS = {
    "10-Q": "quarterly report", "10-K": "annual report",
    "N-30D": "shareholder report", "N-CSR": "annual shareholder report",
    "N-CSRS": "semiannual shareholder report", "NPORT-P": "portfolio holdings report",
}
ITEMS = {
    "1.01": "a material agreement", "2.02": "financial results",
    "5.02": "leadership or executive compensation", "5.07": "a shareholder vote",
}


def archive_prefix(symbol: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(CIKS[symbol])}/"


def disclosures(symbol: str, data: dict, limit: int = 10) -> list[dict]:
    if str(data["cik"]).zfill(10) != CIKS[symbol]:
        raise ValueError("Unexpected filing entity")
    rows = data["filings"]["recent"]
    fields = ("form", "accessionNumber", "acceptanceDateTime", "reportDate", "items", "primaryDocument")
    records = []
    for form, accession, accepted, period, items, document in zip(*(rows[f] for f in fields), strict=True):
        if len(records) >= limit:
            break
        if form not in REPORTS and form not in ("8-K", "497K"):
            continue
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
            raise ValueError("Invalid accession")
        if not re.fullmatch(r"(?:xslFormNPORT-P_\w+/)?[\w-]+\.(?:html?|xml)", document):
            continue
        when = datetime.fromisoformat(accepted)
        if when.tzinfo is None:
            raise ValueError("Missing acceptance timezone")
        title = BRIEFS.get(accession)
        if not title:
            if form in REPORTS and period:
                end = datetime.fromisoformat(period).date()
                title = f"{symbol} files its {REPORTS[form]} for the period ended {end}"
            elif form == "497K":
                title = f"{symbol} files a summary prospectus or supplement on {when.date()}"
            elif form == "8-K":
                topic = next((ITEMS[i] for i in items.split(",") if i in ITEMS), None)
                if not topic:
                    continue
                title = f"{symbol} files an 8-K covering {topic} on {when.date()}"
            else:
                continue
        records.append({
            "headline": title, "publisher": PUBLISHER, "published_at": when.astimezone(timezone.utc),
            "url": archive_prefix(symbol) + accession.replace("-", "") + "/" + document,
        })
    return records
