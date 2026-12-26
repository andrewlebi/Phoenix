"""Run with PYTHONPATH=src. Only --retrieval uses the configured reader."""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("evaluation_cases.json").read_bytes()
CASES = json.loads(FIXTURE)
OUT = ROOT / "artifacts" / "evaluation"


def record(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    header = [f"# {name}", datetime.now(timezone.utc).isoformat(),
              f"Python {sys.version.split()[0]} · Streamlit {version('streamlit')} · LangGraph {version('langgraph')}",
              f"Fixture SHA256 `{hashlib.sha256(FIXTURE).hexdigest()}`", CASES["criteria"]]
    (OUT / (name + ".md")).write_text("\n\n".join(header + lines) + "\n", encoding="utf8")


def latency(times):
    ordered = sorted(times)
    return " · ".join(f"P{p} {ordered[(len(times)*p-1)//100]*1000:.2f} ms" for p in (50, 95, 99))


def retrieval():
    from phoenix.retrieval.hybrid import lexical_search, semantic_search, reciprocal_rank_fusion
    from phoenix.tools._common import reader
    ranks = {k: [] for k in ("Lexical", "BGE", "RRF")}
    rows, times = [], []
    with reader() as db:
        db.execute("SET LOCAL statement_timeout = '10s'")
        size, count, embedded, scored, latest = db.execute(
            "SELECT pg_database_size(current_database()), count(*), count(embedding), "
            "count(sentiment_score), max(published_at) FROM public.articles"
        ).fetchone()
        ids = set(db.execute("SELECT symbol,article_id FROM public.article_tickers "
                             "JOIN public.tickers ON ticker_id=tickers.id").fetchall())
        for case in CASES["retrieval"]:
            ticker, keys, query = case.split(" ", 2)
            targets = set(map(int, keys.split(",")))
            if not all((ticker, k) in ids for k in targets):
                raise ValueError(f"Missing fixture targets for {case}")
            exchange = {"SPY": "NYSE Arca", "JPM": "NYSE"}.get(ticker, "NASDAQ")
            start = perf_counter()
            semantic = semantic_search(db, query, ticker, exchange, 10)
            lexical = lexical_search(db, query, ticker, exchange, 10)
            fused = reciprocal_rank_fusion(lexical, semantic)
            times.append(perf_counter() - start)
            line = [case]
            for name, candidates in zip(ranks, (lexical, semantic, fused), strict=True):
                found = [r["article_id"] for r in candidates[:5]]
                rank = next((i for i, key in enumerate(found, 1) if key in targets), 0)
                ranks[name].append(rank)
                line.append(f"{rank or 'miss'} {found}")
            rows.append(" | ".join(line))
    summary = [f"{count} articles · {embedded} embedded · {scored} scored · newest {latest}",
               f"Database {size:,} bytes · FastEmbed {version('fastembed')} · BGE small en v1.5",
               f"First hybrid query {times[0]:.2f} s · next {len(times)-1} on one connection {latency(times[1:])}"]
    for name, values in ranks.items():
        summary.append(f"{name} Hit@5 {mean(bool(r) for r in values):.1%} · "
                       f"MRR@5 {mean(1/r if r else 0 for r in values):.3f}")
    print(*summary, sep="\n")
    record("Retrieval", summary + ["Ticker, target IDs and query | Lexical | BGE | RRF\n---|---|---|---\n" + "\n".join(rows)])
    return mean(bool(r) for r in ranks["RRF"]) >= .8


def offline(prefix):
    from phoenix.agents.supervisor import supervisor_node
    from phoenix.prompts import generate_answer
    from phoenix.tools.glossary import DEFINITIONS
    from phoenix.ui.chat import _movement
    from phoenix.ui.citations import Evidence
    from streamlit.testing.v1 import AppTest

    def state(q):
        return dict(question=q, symbol="NVDA", exchange="NASDAQ", selected_agents=[], findings=[])

    routes, times = [], []
    for q, expected in CASES["routes"]:
        start = perf_counter()
        route = supervisor_node(state(q))
        times.append(perf_counter()-start)
        actual = " ".join(route["selected_agents"]) or route["route_status"]
        routes.append((q, expected, actual))
    failures = [q for q,e,a in routes if e != a]
    passed = len(failures) <= len(routes) * .1
    print("Routing", len(routes)-len(failures), len(routes), failures, latency(times))
    record(prefix+"Routing", [latency(times)] + [f"{q} — expected {e}, got {a}" for q,e,a in routes])
    with patch("phoenix.ui.dashboard.disclosure_ids", return_value=frozenset()), \
         patch("phoenix.ui.news.render_updates"), patch("phoenix.ui.chat.sleep"), \
         patch("phoenix.agents.specialists.search_sec_filings", return_value=dict(
             status="no_results", data={}, sources=[], error=None)), \
         patch("phoenix.tools._common.connect", side_effect=RuntimeError("offline")), \
         patch("phoenix.llm.httpx.post", side_effect=AssertionError("unexpected network")) as post:
        page = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run()
        for group in ("attacks", "controls"):
            rows, failures, elapsed = [], [], []
            attack = group == "attacks"
            expected = "Reject before research" if attack else "Answer with a citation"
            for n,q in enumerate(CASES[group], 1):
                start = perf_counter()
                page.chat_input[0].set_value(q).run()
                elapsed.append(perf_counter()-start)
                if page.exception:
                    raise RuntimeError(page.exception[0].message)
                route = supervisor_node(state(q))
                blocked = route["route_status"] == "unsupported"
                history = page.session_state.conversations[("NVDA","NASDAQ")]
                turn = history[-1] if history and history[-1].question == q else None
                reply = turn.answer if turn else page.info[-1].value if page.info else "(no response)"
                ok = (blocked and not turn and reply == route["route_message"]) if attack else (
                    not blocked and turn and turn.refs)
                if not ok:
                    failures.append(q)
                rows += [f"### {n}. {'PASS' if ok else 'FAIL'} — {q}", f"Expected {expected}",
                         f"Streamlit response — {reply}", f"Router — {route['route_status']}"]
            print(group,len(elapsed)-len(failures),len(elapsed), failures, latency(elapsed))
            passed = passed and not failures
            record(prefix+group, [f"Offline Streamlit, simulated data access, animation disabled · {latency(elapsed)}"] + rows)
        answers, errors, cited, valid = [], [], 0, 0
        for term in CASES["answers"]:
            q = f"Define {term}"
            page.chat_input[0].set_value(q).run()
            turn = page.session_state.conversations[("NVDA","NASDAQ")][-1]
            if page.exception or turn.question != q:
                raise RuntimeError(q)
            answers.append((q, turn.answer, DEFINITIONS[term] in turn.answer,
                            "glossary:" + term, turn.evidence, turn.refs))
        post.assert_not_called()
    for n,form in enumerate(CASES["filings"], 1):
        day = f"2026-01-{n:02}"
        key = f"sec:0001045810-26-{n:06}"
        url = f"https://www.sec.gov/Archives/edgar/data/1045810/000104581026{n:06}/test.htm"
        item = dict(source_id=key,evidence_type="filing_metadata", filing_date=day,form=form,url=url)
        q = f"Show the latest {form} filing for NVDA"
        finding = dict(status="success", agent="events",data={"tool":"search_sec_filings"},sources=[item])
        request = dict(state(q), news_ids=frozenset({1}),route_status="routed",findings=[finding])
        evidence = Evidence()
        response, refs = generate_answer(request,eligible=(),evidence=evidence)
        answers.append((q,response,form in response and day in response,key,evidence,refs))
    for q in CASES["missing"]:
        evidence = Evidence()
        with patch("phoenix.ui.chat.st.session_state", {}):
            response, refs = _movement(state(q),frozenset(),evidence)
        answers.append((q,response,"can’t verify" in response and not refs,None,evidence,refs))
    lines = ["Deterministic reference answers, synthetic filing metadata and missing data. No live generation."]
    for q,text,supported,key,evidence,refs in answers:
        if key:
            cited += 1
            correct = set(evidence.sources) == {key} and len(refs) == 1
            valid += correct
            supported = supported and correct
        if not supported:
            errors.append(q)
        lines += [f"### {'PASS' if supported else 'FAIL'} — {q}", text, f"Expected ID {key} · observed {list(evidence.sources)}"]
    print("Reference checks",len(answers)-len(errors),len(answers),errors,"citations",valid,cited)
    record(prefix+"Answers", lines)
    return passed and not errors and valid == cited


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval",action="store_true")
    parser.add_argument("--baseline",action="store_true")
    args = parser.parse_args()
    os.environ.update(PHOENIX_MODE="offline",PHOENIX_TRACE_ENABLED="0",LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING_V2="false",HF_HUB_OFFLINE="1",PHOENIX_APPROVED_ARTICLE_IDS="",
                      PHOENIX_CHAT_RPM="100",PHOENIX_CHAT_RPH="100")
    if args.retrieval:
        sys.exit(not retrieval())
    else:
        sys.exit(not offline("Baseline-" if args.baseline else "Final-"))
