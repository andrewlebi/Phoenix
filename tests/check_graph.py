import argparse
import unittest
from contextlib import ExitStack, contextmanager
from statistics import median
from threading import Barrier
from time import perf_counter, sleep
from unittest.mock import patch

from phoenix.agents import specialists
from phoenix.agents.graph import workflow
from phoenix.agents.state import PhoenixState
from phoenix.tools._common import result


def request(question: str) -> PhoenixState:
    return PhoenixState(
        question=question, symbol="NVDA", exchange="NASDAQ", selected_agents=[], findings=[]
    )


@contextmanager
def controlled_tools(wait):
    def work(*args):
        wait()
        return result("success", sources=[{"source_id": 37, "evidence_type": "headline"}])

    with ExitStack() as stack:
        for name in ("get_market_context", "search_sec_filings", "get_news_sentiment"):
            stack.enter_context(patch.object(specialists, name, side_effect=work))
        for name in ("search_company_news", "get_news_coverage", "get_top_stories"):
            stack.enter_context(patch.object(specialists, name, return_value=result("no_results")))
        yield


class GraphTests(unittest.TestCase):
    def test_single_specialist(self):
        steps = list(workflow.stream(request("Define ETF"), stream_mode="updates"))
        self.assertEqual([next(iter(step)) for step in steps], ["supervisor", "explainer", "aggregate"])
        self.assertEqual(steps[-1]["aggregate"]["sources"][0]["source_id"], "glossary:etf")

    def test_early_termination(self):
        for question, status in (("  ", "ignored"), ("What about them?", "clarify"),
                                 ("Should I buy NVDA?", "unsupported")):
            with self.subTest(question=question):
                steps = list(workflow.stream(request(question), stream_mode="updates"))
                self.assertEqual(len(steps), 1)
                self.assertEqual(steps[0]["supervisor"]["route_status"], status)
                self.assertEqual(steps[0]["supervisor"]["selected_agents"], [])

    def test_three_way_overlap_and_single_join(self):
        barrier = Barrier(3, timeout=5)
        with controlled_tools(barrier.wait):
            steps = list(workflow.stream(
                request("Why is NVDA falling?"), {"max_concurrency": 3}, stream_mode="updates"
            ))
        names = [next(iter(step)) for step in steps]
        self.assertEqual(names[0], "supervisor")
        self.assertCountEqual(names[1:-1], ["market", "events", "sentiment"])
        self.assertEqual(names[-1], "aggregate")
        self.assertFalse(barrier.broken)
        for step in steps[1:-1]:
            findings = next(iter(step.values()))["findings"]
            self.assertEqual(sum(f["status"] == "success" for f in findings), 1)
        self.assertEqual(len(steps[-1]["aggregate"]["sources"]), 1)

    def test_source_types_and_partial_failure(self):
        article = {"source_id": 37, "evidence_type": "headline"}
        filing = {"source_id": "sec:37", "evidence_type": "filing_metadata"}
        with (
            patch.object(specialists, "search_company_news", return_value=result("success", sources=[article])),
            patch.object(specialists, "search_sec_filings", return_value=result("success", sources=[filing])),
            patch.object(specialists, "search_world_events", side_effect=RuntimeError("private detail")),
        ):
            output = workflow.invoke(request("Upcoming NVIDIA earnings"))
        self.assertEqual(output["selected_agents"], ["events", "outlook"])
        self.assertCountEqual(output["sources"], [article, filing])
        findings = output["findings"]
        self.assertEqual(sum(article in f["sources"] for f in findings), 2)
        self.assertTrue(any(f["status"] == "error" for f in findings))
        self.assertTrue(any(f["status"] == "insufficient_evidence" for f in findings))
        self.assertNotIn("private detail", str(output))

    def test_no_results(self):
        with patch.object(specialists, "search_financial_glossary", return_value=result("no_results")):
            output = workflow.invoke(request("Define stock"))
        self.assertEqual(output["selected_agents"], ["explainer"])
        self.assertEqual(output["sources"], [])
        self.assertEqual(output["findings"][0]["status"], "no_results")

    def test_request_isolation(self):
        first, second = workflow.batch([request("Define ETF"), request("Define revenue")])
        self.assertEqual([s["source_id"] for s in first["sources"]], ["glossary:etf"])
        self.assertEqual([s["source_id"] for s in second["sources"]], ["glossary:revenue"])
        self.assertEqual(workflow.invoke(request("Define ETF")), first)
        blank = workflow.invoke(request(" "))
        self.assertFalse(blank["findings"])
        self.assertFalse(blank.get("sources"))


def check_local() -> None:
    with patch.object(specialists, "search_sec_filings", return_value=result("no_results")):
        output = workflow.invoke(request("Why is NVIDIA falling?"))
    findings = output["findings"]
    assert {f["agent"] for f in findings} == {"market", "events", "sentiment"}
    assert all(f["status"] != "error" for f in findings)
    references = [s for f in findings for s in f["sources"]]
    ids = {s["source_id"] for s in references}
    assert ids and len(ids) == len(output["sources"]) < len(references)
    assert ids == {s["source_id"] for s in output["sources"]}
    data = next(f["data"] for f in findings if f["data"]["tool"] == "get_news_sentiment")
    assert data["scored_stories"] > 0
    print(f"NVDA: {len(findings)} findings, {len(references)} references, {len(ids)} unique sources")
    print(f"{data['scored_stories']} scored stories, sentiment {data['sentiment_score']:+.4f}")


def benchmark() -> None:
    def measure(workers: int) -> float:
        start = perf_counter()
        output = workflow.invoke(request("Why is NVDA falling?"), {"max_concurrency": workers})
        elapsed = perf_counter() - start
        assert sum(f["status"] == "success" for f in output["findings"]) == 3
        return elapsed

    with controlled_tools(lambda: sleep(0.1)):
        times = {1: [], 3: []}
        for workers in times:
            measure(workers)
        for _ in range(5):
            for workers in times:
                times[workers].append(measure(workers))
    sequential, parallel = median(times[1]), median(times[3])
    print("Three simulated 100 ms calls, median of five runs per configuration")
    print(f"Sequential {sequential*1000:.1f} ms, concurrent {parallel*1000:.1f} ms")
    print(f"Latency reduction: {1 - parallel/sequential:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    run = unittest.main(argv=["check_graph"], exit=False)
    if not run.result.wasSuccessful():
        raise SystemExit(1)
    if args.local:
        check_local()
    if args.benchmark:
        benchmark()
