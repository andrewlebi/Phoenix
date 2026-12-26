"""Serving policy for the frozen 13-class financial event classifier."""

import re

MODEL = "deberta-20261223T223402Z"
THRESHOLD = 0.80
LABELS = {
    "earnings_guidance": "Earnings & guidance",
    "analyst_ratings": "Analyst ratings",
    "product_launch": "Product launches",
    "deals_partnerships": "Deals & partnerships",
    "legal_regulatory": "Legal & regulatory",
    "leadership_insiders": "Leadership & insiders",
    "capital_actions": "Capital actions",
    "conflict_geopolitics": "Conflict & geopolitics",
    "trade_tariffs": "Trade & tariffs",
    "rates_economy": "Rates & economy",
    "politics_government": "Politics & government",
    "technology_breakthrough": "Technology breakthroughs",
    "general_news": "General news",
}

RULES = (
    ("trade_tariffs", r"tariffs?|export controls?|import duties|chip diversion"),
    ("conflict_geopolitics", r"war|ceasefire|invasion|armed conflict|airstrikes?"),
    ("rates_economy", r"inflation|interest rates?|federal reserve|gdp|unemployment"),
    ("analyst_ratings", r"price target|upgrades?|downgrades?|buy rating|sell rating"),
    (
        "legal_regulatory",
        r"lawsuit|regulator[s]?|antitrust|sues?|fined|subpoena|investigation",
    ),
    ("capital_actions", r"dividends?|repurchase|buyback|stock split|debt|bonds?"),
    ("deals_partnerships", r"acquisition|acquire[sd]?|merger|partnership|takeover"),
    (
        "leadership_insiders",
        r"appoints?|resigns?|resignation|steps down|director|ceo|cfo|insiders?",
    ),
    (
        "earnings_guidance",
        r"quarterly report|annual report|financial results|earnings|revenue|guidance",
    ),
    ("politics_government", r"senate|election|congress|government"),
    ("technology_breakthrough", r"breakthrough|first successful|researchers discover"),
    ("product_launch", r"launches|unveils|introduces|releases new"),
)


def rule_label(title: str) -> str:
    for label, pattern in RULES:
        if re.search(rf"\b(?:{pattern})\b", title, re.I):
            return label
    return "general_news"


def classify(article: dict) -> tuple[str, str]:
    """Only use scores from the evaluated export. Keep stored scores for later review."""
    label = article.get("event_label")
    score = article.get("event_confidence")
    if (
        article.get("event_model") == MODEL
        and label in LABELS
        and type(score) in (int, float)
        and THRESHOLD <= score <= 1
    ):
        return label, "DeBERTa"
    return rule_label(article["headline"]), "Rules"
