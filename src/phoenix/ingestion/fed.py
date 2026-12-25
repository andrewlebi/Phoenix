import json

import httpx

from phoenix.ingestion.feeds import FED_FEED, FED_SCORES, parse_releases
from phoenix.models.sentiment import MODEL_NAME, predict_sentiment


def refresh_fed() -> None:
    response = httpx.get(FED_FEED, timeout=10)
    response.raise_for_status()
    releases = parse_releases(response.content)
    predictions = predict_sentiment([title for _, title, _ in releases])
    rows = [
        {"date": day.isoformat(), "title": title, "url": url, "score": round(prediction["score"], 5)}
        for (day, title, url), prediction in zip(releases, predictions, strict=True)
    ]
    snapshot = {"model": MODEL_NAME, "source": FED_FEED, "releases": rows}
    FED_SCORES.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    refresh_fed()
