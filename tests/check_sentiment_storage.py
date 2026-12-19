from math import isclose
from unittest.mock import patch

from psycopg.errors import CheckViolation

from phoenix.database.connection import connect
from phoenix.models.sentiment import (
    MODEL_NAME,
    analyze_pending_articles,
    get_pending_articles,
    predict_sentiment,
    save_predictions,
)


def check_storage() -> None:
    with connect("reader", local=True) as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.headline, a.sentiment_label, a.sentiment_positive,
                   a.sentiment_negative, a.sentiment_neutral, a.sentiment_score,
                   a.sentiment_model, a.sentiment_analyzed_at
            FROM public.articles a
            JOIN public.article_tickers link ON link.article_id = a.id
            JOIN public.tickers t ON t.id = link.ticker_id
            WHERE t.symbol = 'NVDA' AND t.exchange = 'NASDAQ' AND t.is_active
            ORDER BY a.id LIMIT 6
            """
        ).fetchall()
    assert len(rows) == 6
    articles = [row[:2] for row in rows]
    predictions = predict_sentiment([headline for _, headline in articles])
    for row, prediction in zip(rows, predictions, strict=True):
        assert row[2] == prediction["label"] and row[7] == MODEL_NAME and row[8]
        for value, key in zip(row[3:7], ("positive", "negative", "neutral", "score"), strict=True):
            assert isclose(value, prediction[key], abs_tol=1e-5)
    print("Six stored predictions match fresh inference")

    with patch("phoenix.models.sentiment.predict_sentiment", side_effect=AssertionError):
        assert analyze_pending_articles() == {"pending": 0, "generated": 0, "stored": 0}
    print("Replay skipped inference")

    with connect("writer", local=True) as conn, conn.transaction(force_rollback=True):
        if conn.execute("SELECT current_database(), current_user").fetchone() != (
            "phoenix_test", "phoenix_writer"
        ):
            raise RuntimeError("Expected the local phoenix_test writer")
        conn.execute(
            "UPDATE public.articles SET sentiment_model = 'old' WHERE id = ANY(%s)",
            ([row[0] for row in articles[:2]],),
        )
        pending = get_pending_articles(conn, "NVDA", "NASDAQ")
        assert pending == articles[:2]
        assert save_predictions(conn, [(pending[0][0], "stale")], predictions[:1]) == 0
        for change in (
            {"label": "invalid"}, {"positive": 1.2}, {"negative": -0.1},
            {"neutral": None}, {"score": 2.0}, {"score": 0.12345},
            {"positive": 0.7, "negative": 0.7, "neutral": 0.7, "score": 0.0},
        ):
            try:
                save_predictions(conn, pending, [predictions[0], predictions[1] | change])
            except CheckViolation:
                assert get_pending_articles(conn, "NVDA", "NASDAQ") == pending
            else:
                raise AssertionError(f"Accepted invalid prediction: {change}")
        assert save_predictions(conn, pending, predictions[:2]) == 2
        assert save_predictions(conn, pending, predictions[:2]) == 0
    print("Constraints, atomicity, stale headline, model change and repeat writes passed")


if __name__ == "__main__":
    check_storage()
