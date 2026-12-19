import argparse
from math import isclose
from statistics import median
from time import perf_counter

import psutil
import torch

from phoenix.models.sentiment import MODEL_NAME, Prediction, load_finbert, predict_sentiment


HEADLINES = [
    "NVIDIA reports record quarterly revenue.",
    "Apple lowers revenue guidance amid declining demand.",
    "Microsoft schedules its annual shareholder meeting.",
    "JPMorgan increases its quarterly dividend.",
    "Tesla reports a significant decline in vehicle deliveries.",
    "Amazon announces the date of its earnings call.",
    "NVIDIA beats earnings expectations but lowers guidance.",
    "The company reports a smaller loss than analysts expected.",
]
LABELS = ("positive", "negative", "neutral")


def validate(result: Prediction) -> None:
    values = [result[key] for key in LABELS]
    assert all(0 <= value <= 1 for value in values)
    assert isclose(sum(values), 1, abs_tol=1e-6)
    assert result["label"] == LABELS[values.index(max(values))]
    assert -1 <= result["score"] <= 1
    assert isclose(result["score"], result["positive"] - result["negative"])
    assert result["model"] == MODEL_NAME


def benchmark(headlines: list[str]) -> None:
    predict_sentiment(headlines)
    times = []
    for _ in range(5):
        start = perf_counter()
        predict_sentiment(headlines)
        times.append(perf_counter() - start)
    elapsed = median(times)
    n = len(headlines)
    print(f"{n} headline(s), median of 5: {elapsed * 1000:.2f} ms, "
          f"{n / elapsed:.2f} headlines/s, {elapsed * 1000 / n:.2f} ms/headline")


def check_local() -> None:
    from phoenix.database.connection import connect

    with connect("reader", local=True) as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.headline
            FROM public.articles a
            JOIN public.article_tickers link ON link.article_id = a.id
            JOIN public.tickers t ON t.id = link.ticker_id
            WHERE t.symbol = %s AND t.exchange = %s
            ORDER BY a.id
            LIMIT 6
            """,
            ("NVDA", "NASDAQ"),
        ).fetchall()
    if len(rows) != 6:
        raise AssertionError("Expected six local NVDA headlines")
    results = predict_sentiment([headline for _, headline in rows])
    for (article_id, _), result in zip(rows, results, strict=True):
        validate(result)
        print(f"NVDA {article_id}: {result['label']} {result['score']:+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    assert predict_sentiment([]) == []
    process = psutil.Process()
    before = process.memory_info().rss
    start = perf_counter()
    _, model = load_finbert()
    print(f"Load: {perf_counter() - start:.3f} s, CPU threads: {torch.get_num_threads()}")
    assert model.device.type == "cpu" and not model.training
    results = predict_sentiment(HEADLINES, batch_size=3)
    for headline, result in zip(HEADLINES, results, strict=True):
        validate(result)
        single = predict_sentiment([headline])[0]
        assert single["label"] == result["label"]
        for key in LABELS:
            assert isclose(single[key], result[key], abs_tol=1e-5)
        print(f"{result['label']:8} {result['score']:+.4f}  {headline}")
    benchmark(HEADLINES[:1])
    benchmark(HEADLINES)
    if args.local:
        check_local()
    after = process.memory_info().rss
    print(f"Process RSS after imports: {before / 2**20:.1f} MiB, after checks: {after / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
