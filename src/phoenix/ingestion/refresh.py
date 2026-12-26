import argparse
import os
import time

import httpx
from dotenv import dotenv_values
from pgvector.psycopg import register_vector

from phoenix.database.connection import connect
from phoenix.ingestion.business import business_records
from phoenix.ingestion.disclosures import CIKS, EXCHANGES, disclosures
from phoenix.ingestion.events import backfill
from phoenix.ingestion.feeds import WIRE_NAMES, wire_records
from phoenix.ingestion.persistence import get_ticker_id, insert_article, link_article_ticker
from phoenix.ingestion.sec import fetch_submissions
from phoenix.ingestion.senate import senate_briefs
from phoenix.models.sentiment import MODEL_NAME as FINBERT, predict_sentiment, save_predictions
from phoenix.retrieval.embeddings import MODEL_NAME as BGE, generate_embeddings, save_embeddings
from phoenix.retrieval.semantic import load_embedding_model


def pending(records: list[tuple[str, dict]], local: bool) -> list[tuple[str, dict]]:
    with connect("reader", local=local) as conn:
        rows = conn.execute("""
            SELECT a.url, a.headline, a.publisher, a.embedding_model, a.sentiment_model, t.symbol
            FROM public.articles a
            LEFT JOIN public.article_tickers x ON x.article_id = a.id
            LEFT JOIN public.tickers t ON t.id = x.ticker_id
            WHERE a.url = ANY(%s)
        """, ([record["url"] for _, record in records],)).fetchall()
    complete = set(rows)
    return [(symbol, r) for symbol, r in records
            if (r["url"], r["headline"], r["publisher"], BGE, FINBERT, symbol) not in complete]


def fetch_wire() -> list[tuple[str, dict]]:
    records = []
    with httpx.Client(timeout=10) as client:
        for symbol in WIRE_NAMES:
            response = client.get(f"https://capitaldatawire.com/feeds/asset/{symbol}.rss")
            response.raise_for_status()
            records.extend((symbol, row) for row in wire_records(symbol, response.content))
            time.sleep(.5)
    return records


def fetch_disclosures() -> list[tuple[str, dict]]:
    email = os.getenv("SEC_CONTACT_EMAIL") or dotenv_values(".env", interpolate=False).get("SEC_CONTACT_EMAIL")
    if not email:
        raise ValueError("Set SEC_CONTACT_EMAIL")
    records = []
    for symbol, cik in CIKS.items():
        data = fetch_submissions(cik, email)
        records.extend((symbol, r) for r in disclosures(symbol, data))
        time.sleep(.5)
    return records


def refresh(targets: list[str], *, source: str = "all") -> None:
    records = []
    if source in ("all", "sec"):
        records.extend(fetch_disclosures())
    if source in ("all", "wire"):
        records.extend(fetch_wire())
    if source in ("all", "senate"):
        records.extend(senate_briefs())
    if source in ("all", "business"):
        records.extend(business_records())
    store_records(targets, records)
    for target in targets:
        count = backfill(local=target == "local")
        print(f"{target}: {count} event predictions")


def store_records(targets: list[str], records: list[tuple[str, dict]]) -> None:
    if not targets or not set(targets) <= {"local", "supabase"}:
        raise ValueError("Invalid database target")
    jobs = {target: pending(records, target == "local") for target in targets}
    unique = {r["url"]: r["headline"] for batch in jobs.values() for _, r in batch}
    print(f"Fetched {len(records)} ticker matches, {len(unique)} articles need processing", flush=True)
    if not unique:
        return
    titles = list(unique.values())
    vectors = generate_embeddings(load_embedding_model(), titles)
    predictions = predict_sentiment(titles)
    indexes = {url: i for i, url in enumerate(unique)}
    for target, batch in jobs.items():
        if not batch:
            continue
        local = target == "local"
        with connect("writer", local=local) as conn:
            identity = conn.execute("SELECT current_database(), current_user").fetchone()
            if identity != ("phoenix_test" if local else "postgres", "phoenix_writer"):
                raise RuntimeError("Unexpected database or role")
            if not local:
                conn.execute("SET LOCAL search_path = pg_catalog, extensions, public")
            register_vector(conn)
            tickers = {s: get_ticker_id(conn, s, EXCHANGES[s]) for s in CIKS}
            articles = {}
            for symbol, record in batch:
                article_id, inserted = insert_article(conn, record)
                if not inserted:
                    existing = conn.execute(
                        "SELECT headline, publisher FROM public.articles WHERE id = %s", (article_id,)
                    ).fetchone()
                    if existing != (record["headline"], record["publisher"]):
                        raise ValueError("Conflicting source record, review before importing")
                link_article_ticker(conn, article_id, tickers[symbol])
                articles[article_id, record["headline"]] = indexes[record["url"]]
            embedded = save_embeddings(conn, list(articles), vectors[list(articles.values())])
            scored = save_predictions(conn, list(articles), [predictions[i] for i in articles.values()])
        print(f"{target}: {embedded} embeddings, {scored} sentiment scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("targets", nargs="+", choices=["local", "supabase"])
    parser.add_argument("--source", choices=["all", "sec", "wire", "senate", "business", "events"], default="all")
    args = parser.parse_args()
    refresh(args.targets, source=args.source)
