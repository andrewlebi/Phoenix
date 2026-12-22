import re
from urllib.parse import quote, urlsplit

from phoenix.safety.validation import Answer, LIMITATIONS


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


def render_answer(answer: Answer, sources: dict[int | str, dict]) -> tuple[str, list[str]]:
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
            if source["evidence_type"] == "glossary":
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
            markers.append(marker)
            if number > len(references):
                references.append(f"{number}. {reference}")
        text = _escape(claim["text"])
        if not text.endswith((".", "!", "?")):
            text += "."
        sentences.append(text + " , ".join(markers))
    sentences.extend(LIMITATIONS[code] for code in answer["limitations"])
    return " ".join(sentences), references


def show_sources(references: list[str]) -> None:
    if references:
        import streamlit as st

        with st.expander(f"Sources ({len(references)})"):
            st.markdown("\n".join(references))
