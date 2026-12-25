import re
from dataclasses import dataclass

from phoenix.ingestion.disclosures import BRIEFS
from phoenix.safety.guardrails import input_issue, normalized
from phoenix.tools.glossary import DEFINITIONS
from phoenix.tools.sentiment import score_text
from phoenix.ui.citations import Evidence, render_answer


DISPLAY_TURNS = 12
CONTEXT_TURNS = 6
CLARIFY = "Which source or financial term do you mean? Please name it or give its citation number."
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
REFERENCE = re.compile(
    r"(?:(?:explain|show|tell me more about|what about|what did|what does|what was|summarize|expand on) )?"
    r"(?:the )?(?:(source|citation|article|filing) )?#?"
    r"(" + "|".join(ORDINALS) + r"|\d{1,2})(?: (one|source|citation|article|filing))?"
    r"(?: disclose| report| say| mean)?"
)


@dataclass
class Turn:
    question: str
    answer: str
    refs: list[str]
    evidence: Evidence | None
    method: str = ""


def remember(history: list[Turn], turn: Turn) -> None:
    history.append(turn)
    del history[:-DISPLAY_TURNS]
    if len(history) > CONTEXT_TURNS:
        history[-CONTEXT_TURNS - 1].evidence = None


def _definition(term: str) -> dict:
    return {"term": term, "definition": DEFINITIONS[term], "evidence_type": "glossary"}


def _reply(sources: dict, output: Evidence) -> tuple[str, list[str]]:
    claims = []
    for key, source in sources.items():
        kind = source["evidence_type"]
        if kind == "filing_metadata":
            label = f"Form {source['form']} was filed on {source['filing_date']}. "
            if source.get("report_date") and source["form"] in ("10-Q", "10-K"):
                label += f"It covers the period ending {source['report_date'][:10]}. "
            brief = BRIEFS.get(key.removeprefix("sec:"))
            if brief:
                label += f"Phoenix’s brief for this filing says “{brief}”"
            else:
                label += "The filing metadata alone cannot confirm the full details"
        elif kind == "headline":
            label = f"The earlier headline from {source['publisher']} was “{source['headline']}”"
            if input_issue(label) or re.search(r"https?://|www\.", label, re.I):
                return CLARIFY, []
            if re.search(r"\b(layoffs?|cuts jobs|job cuts)\b", label, re.I):
                label += ". Job cuts can reduce payroll costs but may also involve severance expenses. The headline doesn’t give the net effect"
            elif re.search(r"\b(holdings|13F)\b", label, re.I):
                label += ". Reported holdings describe a past snapshot. They may have changed since the reporting date"
            else:
                label += ". The headline alone cannot verify further details"
        else:
            label = source["definition"]
        claims.append({"text": label, "source_ids": [key]})
    answer = {"claims": claims, "limitations": [], "insufficient_evidence": False}
    return render_answer(answer, sources, evidence=output)


def _sentiment(last: Evidence, approved: frozenset[int], output: Evidence) -> tuple[str, list[str]]:
    coverage = last.coverage
    if not coverage or coverage["news_sentiment"] is None:
        return CLARIFY, []
    ids = coverage["source_ids"]
    if not ids or not set(ids) <= approved or not set(ids) <= last.sources.keys():
        return "I need a fresh, fully cited sentiment sample. Please ask for news sentiment again.", []
    sources = {key: last.sources[key] for key in ids}
    key = "glossary:news sentiment score"
    sources[key] = _definition("news sentiment score")
    summary = (f"The earlier sample averaged {score_text(coverage['news_sentiment'])} across "
               f"{coverage['scored_stories']} scored stories.")
    claims = [{"text": summary, "source_ids": ids}]
    ranked = sorted(coverage.get("story_scores", []), key=lambda pair: pair[0])
    for direction, entries in (("lowest", ranked), ("highest", ranked[::-1])):
        for score, members in entries:
            if not members or not set(members) <= set(ids):
                continue
            title = sources[members[0]]["headline"]
            if input_issue(title) or re.search(r"https?://|www\.", title, re.I):
                continue
            if ranked[0][0] != ranked[-1][0]:
                claims.append({"text": f"The {direction} story score was {score_text(score)} for “{title}”",
                               "source_ids": members})
            break
    output.coverage = coverage
    claims.append({"text": sources[key]["definition"], "source_ids": [key]})
    return render_answer({"claims": claims, "limitations": [], "insufficient_evidence": False},
                         sources, evidence=output, compact=True)


def follow_up(
    question: str, history: list[Turn], approved: frozenset[int], output: Evidence,
) -> tuple[str, list[str]] | None:
    text = normalized(question).rstrip("?.!")
    recent = [turn.evidence for turn in reversed(history[-CONTEXT_TURNS:]) if turn.evidence]
    last = recent[0] if recent else Evidence()
    match = REFERENCE.fullmatch(text)
    if match:
        before, value, after = match.groups()
        if before and after:
            return CLARIFY, []
        target = before or after
        kind = {"article": "headline", "filing": "filing_metadata"}.get(target)
        sources = last.sources
        if kind:
            for entry in recent:
                sources = {k: s for k, s in entry.sources.items() if s["evidence_type"] == kind}
                if sources:
                    break
        pos = int(value) if value.isdecimal() else ORDINALS.index(value) + 1
        if not 1 <= pos <= len(sources):
            return CLARIFY, []
        key = list(sources)[pos - 1]
        source = sources[key]
        if source["evidence_type"] == "headline" and key not in approved:
            return "That headline is no longer available for this answer.", []
        selected = {key: source}
        if source["evidence_type"] == "filing_metadata":
            form = source["form"].lower()
            selected[f"glossary:{form}"] = _definition(form)
        return _reply(selected, output)

    if re.fullmatch(r"why(?: is|'s) (?:it|that|(?:the )?(?:news )?sentiment) (?:so )?(?:negative|positive|neutral)", text) or (
        last.coverage and text in ("why", "why is that", "what drove that", "what drove the score",
                                  "what's driving that", "how is it calculated", "which stories drove that")
    ):
        return _sentiment(last, approved, output)

    terms = [s["term"] for s in last.sources.values() if s["evidence_type"] == "glossary"]
    term = terms[0] if len(terms) == 1 else None
    if text in ("how often are they paid", "how often is it paid", "how often do they pay"):
        if term != "dividend":
            return CLARIFY, []
        terms = ["dividend frequency"]
    elif text in ("how is it calculated", "how do you calculate it", "how is that calculated"):
        if term not in ("market capitalization", "p/e ratio"):
            return CLARIFY, []
    elif comparison := re.fullmatch(
        r"how (?:is it different from|does it differ from|does it compare to) (?:an? )?(stock|etf|10-k|10-q|8-k)",
        text,
    ):
        other = comparison[1]
        if term == other or not any({term, other} <= group for group in ({"stock", "etf"}, {"10-k", "10-q", "8-k"})):
            return CLARIFY, []
        terms = [term, other]
    elif text in ("what's the difference between those two", "what is the difference between those two"):
        forms = [s["form"].lower() for s in last.sources.values() if s["evidence_type"] == "filing_metadata"]
        if forms:
            terms = list(dict.fromkeys(forms))
        if len(terms) != 2:
            return CLARIFY, []
    else:
        return None
    return _reply({f"glossary:{t}": _definition(t) for t in terms}, output)
