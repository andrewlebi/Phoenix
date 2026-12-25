import os
from pprint import pprint

import httpx
from dotenv import load_dotenv

COMPANY_CIKS = {
    "NVDA": "0001045810",
    "MSFT": "0000789019",
    "AAPL": "0000320193",
    "JPM": "0000019617",
}

SUPPORTED_FORMS = {"10-K", "10-Q", "8-K"}


def get_cik(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if symbol not in COMPANY_CIKS:
        raise ValueError(f"Unsupported ticker: {symbol}")
    return COMPANY_CIKS[symbol]


def fetch_submissions(cik: str, email: str) -> dict:
    if len(cik) != 10 or not cik.isascii() or not cik.isdigit():
        raise ValueError("Expected a 10-digit CIK")
    email = email.strip()
    if not email or "@" not in email:
        raise ValueError("Provide a contact email for SEC requests")

    response = httpx.get(
        f"https://data.sec.gov/submissions/CIK{cik}.json",
        headers={"User-Agent": f"Phoenix {email}"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or str(data.get("cik")).zfill(10) != cik:
        raise ValueError("SEC response did not match the requested CIK")
    return data


def parse_filings(data: dict, limit: int = 5) -> list[dict]:
    if limit <= 0:
        raise ValueError("Limit must be positive")

    fields = (
        "form", "filingDate", "reportDate", "acceptanceDateTime",
        "accessionNumber", "primaryDocument",
    )
    try:
        cik = str(data["cik"]).zfill(10)
        recent = data["filings"]["recent"]
        columns = [recent[field] for field in fields]
    except (KeyError, TypeError) as error:
        raise ValueError("Missing or malformed SEC filing data") from error

    if len(cik) != 10 or not cik.isascii() or not cik.isdigit():
        raise ValueError("Invalid CIK in SEC filing data")
    if not all(isinstance(column, list) for column in columns):
        raise ValueError("Expected a list for each SEC filing field")

    archive = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}"
    records = []
    for form, filed, reported, accepted, accession, document in zip(*columns, strict=True):
        if form not in SUPPORTED_FORMS:
            continue
        if not accession or not document:
            raise ValueError("Missing SEC accession number or primary document")

        directory = accession.replace("-", "")
        records.append({
            "cik": cik,
            "form": form,
            "filing_date": filed,
            "report_date": reported,
            "accepted_at": accepted,
            "accession_number": accession,
            "primary_document": document,
            "url": f"{archive}/{directory}/{document}",
        })

    records.sort(key=lambda row: (row["filing_date"], row["accepted_at"] or ""), reverse=True)
    return records[:limit]


if __name__ == "__main__":
    load_dotenv()
    cik = get_cik(input("Ticker: "))
    email = os.environ["SEC_CONTACT_EMAIL"]
    pprint(parse_filings(fetch_submissions(cik, email)))
