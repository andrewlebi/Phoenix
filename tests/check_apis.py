import os

import httpx
from dotenv import load_dotenv

PROMPT = "Explain what an ETF is in two sentences without giving investment advice."


def required_setting(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Missing or empty environment variable: {name}")
    return value


def check_gdelt():
    url = "https://api.gdeltproject.org/api/v2/doc/doc"

    params = {
        "query": "NVIDIA sourcelang:english",
        "mode": "ArtList",
        "format": "json",
        "maxrecords": 5,
        "timespan": "7d",
    }

    response = httpx.get(url, params=params, timeout=30)

    if response.status_code == 429:
        print("GDELT rate limit reached. Try again later.")
        return None

    response.raise_for_status()

    data = response.json()
    return data


def check_gnews() -> None:
    key = required_setting("GNEWS_API_KEY")
    response = httpx.get(
        "https://gnews.io/api/v4/search",
        headers={"X-Api-Key": key},
        params={"q": "NVIDIA", "lang": "en", "max": 5, "sortby": "publishedAt"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    articles = data["articles"]
    if not isinstance(articles, list):
        raise ValueError("Expected a list of GNews articles")

    print("Total matches:", data["totalArticles"])
    print("Returned:", len(articles))
    for article in articles:
        print(article["title"])
        print(article["source"]["name"])
        print(article["publishedAt"])
        print(article["url"])
        print()


def check_sec():
    url = "https://data.sec.gov/submissions/CIK0001045810.json"

    email = required_setting("SEC_CONTACT_EMAIL")
    headers = {"User-Agent": f"Phoenix {email}"}

    response = httpx.get(url, headers=headers, timeout=30)
    response.raise_for_status()

    data = response.json()
    recent = data["filings"]["recent"]

    print(data["name"])
    print(data["tickers"])

    for form, date in zip(recent["form"][:5], recent["filingDate"][:5]):
        print(form, date)


def check_gemini():
    key = required_setting("GEMINI_API_KEY")

    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"

    headers = {"x-goog-api-key": key}

    payload = {
        "contents": [
            {"parts": [{"text": PROMPT}]}
        ]
    }

    response = httpx.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()

    data = response.json()
    candidate = data["candidates"][0]
    parts = candidate["content"]["parts"]

    print("Finish reason:", candidate.get("finishReason"))
    print("".join(part.get("text", "") for part in parts if not part.get("thought")))


def check_groq():
    key = required_setting("GROQ_API_KEY")

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {"Authorization": f"Bearer {key}"}

    payload = {
        "model": "openai/gpt-oss-120b",
        "messages": [
            {"role": "user", "content": PROMPT}
        ]
    }

    response = httpx.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()

    data = response.json()
    print(data["choices"][0]["message"]["content"])


if __name__ == "__main__":
    load_dotenv()
    provider = input("Provider (gdelt/gnews/sec/gemini/groq): ").strip().lower()

    match provider:
        case "gdelt":
            data = check_gdelt()
            if data is not None:
                print(data)
        case "gnews":
            check_gnews()
        case "sec":
            check_sec()
        case "gemini":
            check_gemini()
        case "groq":
            check_groq()
        case _:
            print("Invalid provider.")
