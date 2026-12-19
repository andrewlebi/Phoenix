from functools import cache
from typing import TypedDict

import psycopg
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from phoenix.database.connection import connect


MODEL_NAME = "ProsusAI/finbert"


class Prediction(TypedDict):
    label: str
    positive: float
    negative: float
    neutral: float
    score: float
    model: str


@cache
def load_finbert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, use_safetensors=True
    )
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def predict_sentiment(headlines: list[str], batch_size: int = 16) -> list[Prediction]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if not headlines:
        return []
    if any(not text.strip() for text in headlines):
        raise ValueError("Headlines cannot be blank")

    tokenizer, model = load_finbert()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    if sorted(labels) != ["negative", "neutral", "positive"]:
        raise ValueError("Unexpected FinBERT labels")

    predictions: list[Prediction] = []
    for start in range(0, len(headlines), batch_size):
        inputs = tokenizer(
            headlines[start:start + batch_size],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)
        if not torch.isfinite(probabilities).all():
            raise ValueError("FinBERT returned non-finite probabilities")
        for row in probabilities.tolist():
            values = dict(zip(labels, row, strict=True))
            predictions.append(Prediction(
                label=labels[row.index(max(row))],
                positive=values["positive"],
                negative=values["negative"],
                neutral=values["neutral"],
                score=values["positive"] - values["negative"],
                model=MODEL_NAME,
            ))
    return predictions


def get_pending_articles(
    conn: psycopg.Connection, symbol: str, exchange: str, limit: int = 100
) -> list[tuple[int, str]]:
    if limit < 1:
        raise ValueError("Limit must be positive")
    return conn.execute(
        """
        SELECT a.id, a.headline
        FROM public.articles a
        JOIN public.article_tickers link ON link.article_id = a.id
        JOIN public.tickers t ON t.id = link.ticker_id
        WHERE t.symbol = %s AND t.exchange = %s AND t.is_active
          AND a.sentiment_model IS DISTINCT FROM %s
        ORDER BY a.id
        LIMIT %s
        """,
        (symbol.strip().upper(), exchange.strip(), MODEL_NAME, limit),
    ).fetchall()


def save_predictions(
    conn: psycopg.Connection, articles: list[tuple[int, str]], predictions: list[Prediction]
) -> int:
    stored = 0
    with conn.transaction():
        for (article_id, headline), result in zip(articles, predictions, strict=True):
            if result["model"] != MODEL_NAME:
                raise ValueError("Unexpected sentiment model")
            cursor = conn.execute(
                """
                UPDATE public.articles
                SET sentiment_label = %s, sentiment_positive = %s, sentiment_negative = %s,
                    sentiment_neutral = %s, sentiment_score = %s, sentiment_model = %s,
                    sentiment_analyzed_at = NOW()
                WHERE id = %s AND headline = %s AND sentiment_model IS DISTINCT FROM %s
                """,
                (result["label"], result["positive"], result["negative"], result["neutral"],
                 result["score"], MODEL_NAME, article_id, headline, MODEL_NAME),
            )
            stored += cursor.rowcount
    return stored


def analyze_pending_articles(
    symbol: str = "NVDA", exchange: str = "NASDAQ", limit: int = 100
) -> dict[str, int]:
    with connect("reader", local=True) as conn:
        articles = get_pending_articles(conn, symbol, exchange, limit)
    if not articles:
        return {"pending": 0, "generated": 0, "stored": 0}

    predictions = predict_sentiment([headline for _, headline in articles])
    with connect("writer", local=True) as conn:
        identity = conn.execute("SELECT current_database(), current_user").fetchone()
        if identity != ("phoenix_test", "phoenix_writer"):
            raise RuntimeError("Expected the local phoenix_test writer")
        stored = save_predictions(conn, articles, predictions)
    return {"pending": len(articles), "generated": len(predictions), "stored": stored}


if __name__ == "__main__":
    print(analyze_pending_articles())
