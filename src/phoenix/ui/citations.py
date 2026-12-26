import re
from dataclasses import dataclass, field
from urllib.parse import quote, urlsplit

from phoenix.safety.guardrails import input_issue
from phoenix.ingestion.business import LSE_CREDIT, LSE_URL
from phoenix.safety.validation import Answer, Claim, LIMITATIONS
from phoenix.tools.glossary import EDUCATION_LINKS


SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _escape(text: str) -> str:
    return re.sub(r"([\\\[\]*_\x60<>$~|#!])", r"\\\1", " ".join(text.split()))


def _url(source: dict) -> str:
    url = source.get("url")
    if not isinstance(url, str) or any(c.isspace() or not c.isprintable() or c == "\\" for c in url):
        raise ValueError("Invalid citation link")
    parts = urlsplit(url)
    if (parts.scheme not in ("https", "http") or not parts.hostname or parts.username is not None
            or parts.port == 0 or not re.fullmatch(r"[a-zA-Z0-9.-]+", parts.hostname)):
        raise ValueError("Invalid citation link")
    if source["evidence_type"] == "filing_metadata":
        accession = source["source_id"][4:].replace("-", "")
        if (parts.scheme != "https" or parts.netloc != "www.sec.gov"
                or not re.fullmatch(rf"/Archives/edgar/data/\d+/{accession}/[\w.-]+", parts.path)):
            raise ValueError("Invalid filing link")
    return quote(url, safe=":/?#&=%+;,@-._~")


@dataclass
class Evidence:
    sources: dict[int | str, dict] = field(default_factory=dict)
    coverage: dict | None = None
    method: str = ""


def render_answer(
    answer: Answer, sources: dict[int | str, dict], *, evidence: Evidence | None = None,
    compact: bool = False,
) -> tuple[str, list[str]]:
    if answer["insufficient_evidence"]:
        return "I don’t have enough evidence to answer that reliably.", []
    numbers = {}
    references = []
    sentences = []
    for claim in answer["claims"]:
        markers = []
        for key in claim["source_ids"]:
            source = sources[key]
            number = numbers.setdefault(key, len(numbers) + 1)
            marker = str(number).translate(SUPERSCRIPT)
            if source["evidence_type"] == "glossary" and source["term"] in EDUCATION_LINKS:
                label, url = EDUCATION_LINKS[source["term"]]
                marker = f"[{marker}]({url})"
                reference = f"[{label}]({url})"
            elif source["evidence_type"] == "glossary":
                label = f"Phoenix glossary — {source['term']}. {source['definition']}"
                reference = _escape(label)
            else:
                url = _url(source)
                marker = f"[{marker}]({url})"
                if source["evidence_type"] == "filing_metadata":
                    label = f"SEC EDGAR — {source['form']} filed {source['filing_date']}"
                else:
                    label = f"{source['publisher']} — {source['headline']}"
                reference = f"[{_escape(label)}]({url})"
                if url == LSE_URL:
                    reference += f" · {LSE_CREDIT}"
            markers.append(marker)
            if number > len(references):
                references.append(f"{number}. {reference}")
        text = _escape(claim["text"])
        if not text.endswith((".", "!", "?")):
            text += "."
        if compact and len(markers) > 4 and all(numbers[k] == i for i, k in enumerate(claim["source_ids"], 1)):
            sentences.append(text + markers[0] + "–" + markers[-1])
        else:
            sentences.append(text + " , ".join(markers))
    sentences.extend(LIMITATIONS[code] for code in answer["limitations"])
    if evidence is not None:
        evidence.sources = {key: sources[key].copy() for key in numbers}
    return " ".join(sentences), references


def render_facts(
    sources: dict[int | str, dict], coverage: dict | None, *, evidence: Evidence | None = None,
    prefix: str = "AI analysis is temporarily unavailable.",
) -> tuple[str, list[str]]:
    facts: list[Claim] = []
    usable = {}
    for key, source in sources.items():
        kind = source["evidence_type"]
        if kind != "glossary":
            try:
                _url(source)
            except ValueError:
                continue
        if kind == "headline":
            day = (source.get("published_at") or "")[:10]
            label = f"{day} · {source['headline']}" if day else source["headline"]
            if input_issue(label) or re.search(r"https?://|www\.", label, re.I):
                continue
        elif kind == "filing_metadata":
            label = f"{source['filing_date']} · Form {source['form']}"
        else:
            label = source["definition"]
        usable[key] = source
        if len(facts) < 5:
            facts.append(Claim(text=label, source_ids=[key]))
    if not facts:
        return "AI analysis is unavailable and I don’t have verified references to show.", []
    if coverage and all(key in usable for key in coverage["source_ids"]):
        articles = len(coverage["source_ids"])
        stories = coverage["story_count"]
        scored = coverage["scored_stories"]
        label = (f"The sample includes {articles} {'article' if articles == 1 else 'articles'} "
                 f"and {stories} distinct {'story' if stories == 1 else 'stories'}")
        if coverage["news_sentiment"] is not None:
            label += (f". News sentiment averaged {coverage['news_sentiment']:+.2f}"
                      f" across {scored} scored {'story' if scored == 1 else 'stories'}")
        facts.insert(0, Claim(text=label, source_ids=coverage["source_ids"]))
    answer = Answer(claims=facts, limitations=[], insufficient_evidence=False)
    text, refs = render_answer(answer, usable, evidence=evidence, compact=True)
    return f"{prefix} {text}".strip(), refs


def show_sources(references: list[str]) -> None:
    if references:
        import streamlit as st

        with st.expander(f"Sources ({len(references)})"):
            st.markdown("\n".join(references))
