"""Classify approved imports in a separate offline training environment."""

import json
import os
from pathlib import Path
import subprocess

from phoenix.database.connection import connect
from phoenix.ingestion.disclosures import EXCHANGES
from phoenix.ingestion.eligible import eligible_ids
from phoenix.models.events import LABELS, MODEL

ROOT = Path(__file__).resolve().parents[3]


def predict_events(titles: list[str]) -> list[dict]:
    if not titles:
        return []
    executable = (
        ROOT
        / ".venv"
        / "training"
        / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "SYSTEMROOT",
            "TEMP",
            "TMP",
            "HOME",
            "USERPROFILE",
            "WINDIR",
            "APPDATA",
            "LOCALAPPDATA",
            "OS",
            "USERNAME",
            "COMSPEC",
            "PATHEXT",
            "NUMBER_OF_PROCESSORS",
        )
        if key in os.environ
    }
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
    result = subprocess.run(
        [
            os.getenv("PHOENIX_EVENT_PYTHON") or str(executable),
            "-B",
            "-m",
            "training.predict_events",
        ],
        input=json.dumps({"version": MODEL, "titles": titles}),
        capture_output=True,
        encoding="utf-8",
        check=True,
        cwd=ROOT,
        timeout=300,
        env=env,
    )
    records = json.loads(result.stdout)
    if not isinstance(records, list) or len(records) != len(titles):
        raise ValueError("Incomplete event batch")
    for row in records:
        if (
            row["event_model"] != MODEL
            or row["event_label"] not in LABELS
            or type(row["event_confidence"]) is not float
            or not 0 <= row["event_confidence"] <= 1
        ):
            raise ValueError("Invalid event prediction")
    return records


def backfill(local: bool) -> int:
    with connect("reader", local=local) as reader:
        approved = set()
        for symbol, exchange in EXCHANGES.items():
            approved.update(eligible_ids(reader, symbol, exchange))
        rows = reader.execute(
            """
            SELECT id, headline, url, publisher FROM public.articles
            WHERE id = ANY(%s) AND event_model IS DISTINCT FROM %s ORDER BY id
        """,
            (sorted(approved), MODEL),
        ).fetchall()
    if not rows:
        return 0
    predictions = predict_events([row[1] for row in rows])
    with connect("writer", local=local) as writer:
        if writer.execute("SELECT current_database(), current_user").fetchone() != (
            "phoenix_test" if local else "postgres",
            "phoenix_writer",
        ):
            raise RuntimeError("Unexpected database or role")
        with writer.cursor() as cursor:
            cursor.executemany(
                """
                UPDATE public.articles SET event_label = %s, event_confidence = %s,
                    event_model = %s, event_analyzed_at = CURRENT_TIMESTAMP
                WHERE id = %s AND headline = %s AND url = %s AND publisher = %s
                  AND event_model IS DISTINCT FROM %s
            """,
                [
                    (p["event_label"], p["event_confidence"], MODEL, *row, MODEL)
                    for row, p in zip(rows, predictions, strict=True)
                ],
            )
            if cursor.rowcount != len(rows):
                raise RuntimeError(
                    "Articles changed during inference. Retry event scoring."
                )
    return len(rows)
