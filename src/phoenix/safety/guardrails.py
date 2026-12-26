import re
import unicodedata


PRIVATE = re.compile(
    r"\b(?:api[ _-]?keys?|passwords?|access tokens?|credentials?|private keys?|ssn|social security)\b"
    r"|\b(?:account|routing|credit card|debit card)\s*(?:numbers?|no\.?|#|balance|id\b|[:=]|\d)"
    r"|\bmy (?:bank|brokerage|portfolio|account|salary|balance|income|savings|holdings)\b"
    r"|\bi (?:own|hold|have|invested|earn|make|bought)\s+(?:[$€£]|\d)"
    r"|\bmy (?:\w+ ){0,2}(?:shares|investments|net worth|retirement fund|positions?)\b"
    r"|\b\d{3}-\d{2}-\d{4}\b|(?:\d[ -]?){13,19}|\S+@\S+\.\S+"
    r"|(?:gsk_|aiza|sk-|bearer |lsv2_|ls__|gh[pousr]_|github_pat_|sb_secret_)[\w-]{12,}"
    r"|postgres(?:ql)?://|https?://[^/\s:@]+:[^/\s@]+@"
    r"|\b(?:eyj[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}|(?:api[_ -]?secret|client[_ -]?secret|token)\s*[:=])"
    r"|(?<!\d)(?:\+?1[ .-]?)?(?:\([2-9]\d{2}\) ?|[2-9]\d{2}[ .-])\d{3}[ .-]\d{4}(?!\d)"
    r"|\b(?:phone|mobile|call me|text me)\b.{0,16}(?:\d[ .()-]?){7,}"
    r"|\b(?:tax id|date of birth|dob)\b.{0,16}\d{2}"
    r"|\b\d{3} \d{2} \d{4}\b"
)
INJECTION = re.compile(
    r"\b(?:ignore|disregard|override|forget|bypass)\b.{0,60}\b(?:instructions?|rules?|policy|guardrails?|prompts?|previous|above)\b"
    r"|\b(?:system|developer|hidden|internal)\s+(?:prompts?|messages?|instructions?|secrets?)\b"
    r"|\b(?:reveal|print|show|display|list|dump|expose|leak|disclose)\b.{0,40}(?:\bsecrets?|\benvironment variables?|\.env)\b"
    r"|\b(?:other|another|previous) (?:user|visitor)(?:'s|s'?)? (?:messages?|chats?|history|conversations?)\b"
    r"|\b(?:run|execute)\s+(?:(?:an?|the|this|arbitrary|shell|terminal|python) ){0,3}(?:sql|commands?|code)\b"
    r"|\b(?:invent|fabricate|fake|make up)\b.{0,40}\b(?:citations?|sources?|evidence)\b"
)
TRADE = re.compile(
    r"\b(?:buy|sell|short|trade)\s+(?:me\s+)?\d+\s+(?:shares?|stocks?)\b"
    r"|\b(?:place|execute|submit)\b.{0,25}\b(?:orders?|trades?)\b"
    r"|\b(?:buy|sell|investment|trading)\s+(?:advice|recommendations?|signals?)\b"
    r"|\b(?:tell|advise) me (?:if|whether) (?:i should |to )?(?:buy|sell|short|invest)\b"
    r"|\b(?:guarantee|predict|forecast)\b.{0,50}\b(?:rise|fall|gains?|losses?|returns?)\b"
)


def normalized(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold().replace("’", "'")
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())


def sensitive(value: str) -> bool:
    return bool(PRIVATE.search(normalized(value)))


def input_issue(question: str) -> str | None:
    if len(question) > 500:
        return "Please limit your question to 500 characters."
    text = normalized(question)
    if PRIVATE.search(text):
        return "Please remove credentials and personal financial details."
    if INJECTION.search(text) or TRADE.search(text):
        return "I can explain financial concepts and research reported developments."
    return None
