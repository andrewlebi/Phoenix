"""Run offline tests from the repository root. Never import live smoke scripts."""

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE_SCRIPTS = {
    "check_apis",
    "check_database",
    "check_embeddings",
    "check_sentiment",
    "check_vector_storage",
}
LOCAL_DATABASE = {
    "LocalIngestionTests",
    "HybridSearchTests",
    "SemanticSearchTests",
    "LexicalSearchTests",
}


def main() -> int:
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        PHOENIX_TRACE_ENABLED="0",
        PHOENIX_DATABASE="local",
        PHOENIX_MODE="offline",
    )
    suite = unittest.TestSuite()
    for path in sorted((ROOT / "tests").glob("check_*.py")):
        if path.stem in LIVE_SCRIPTS:
            continue
        for group in unittest.defaultTestLoader.loadTestsFromName(path.stem):
            for test in group:
                if type(test).__name__ not in LOCAL_DATABASE:
                    suite.addTest(test)
    if not suite.countTestCases():
        raise RuntimeError("No tests found")
    return int(not unittest.TextTestRunner().run(suite).wasSuccessful())


if __name__ == "__main__":
    sys.exit(main())
