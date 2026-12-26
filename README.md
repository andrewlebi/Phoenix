# Phoenix

Phoenix is a stock market research tool for people getting into investing and swing trading. Pick a stock or ETF, explore its price chart, and ask questions about the headlines and filings behind it.

[![Phoenix checks](https://github.com/andrewlebi/Phoenix/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/andrewlebi/Phoenix/actions/workflows/ci.yml)

## Features

- **Interactive dashboard** — Explore NVDA, AAPL, MSFT, JPM, SPY and QQQ with TradingView charts, news and a market calendar.
- **Ask Phoenix** — Learn to read candles and volume, compare account types or ask what a company disclosed. Follow numbered citations to the original sources.
- **Headline sentiment** — Filter by source and date, then select a point to inspect the stories behind it. Each distinct story counts once.

## Demo

![Phoenix explaining volume bars beside the NVIDIA chart from TradingView](docs/dashboard.png)

<details>
<summary>Explore the headline sentiment chart</summary>

![NVDA sentiment with a one-month historical sample and source filters](docs/sentiment.png)

</details>

## Agent Workflow

```mermaid
flowchart TD
    Q[Question and selected ticker] --> G{Safety and session checks}
    G -->|Blocked| X[Explain limits]
    G -->|Chart or brokerage help| H[Cited reference answer]
    G -->|Research| S{LangGraph supervisor}
    S --> M[Market context]
    S --> E[Events and filings]
    S --> T[Sentiment]
    S --> O[Outlook and calendar]
    S --> F[Financial explainer]
    M & E & T & O & F --> A[Combine evidence by source ID]
    A --> R[Generate or summarize from references]
    R --> V[Validate claims and citation IDs]
    V --> D[Linked answer or insufficient evidence]
```

The supervisor selects one or more specialists. They can run in parallel. A separate FastMCP server exposes nine read-only tools over standard input and output.

## Retrieval-Augmented Generation (RAG)

For company searches, PostgreSQL matches keywords while pgvector compares **BGE-small-en-v1.5** embeddings by cosine similarity. Reciprocal Rank Fusion adds `1 / (60 + rank)` for each list a headline appears in. By default, Phoenix combines up to ten candidates per list and keeps five. Python builds citation links from retrieved records. Recent news and sentiment can use stored samples directly.

## Technologies Used

- **Application** — Python, Streamlit, Plotly, Supabase, LangGraph and optional LangSmith tracing.
- **Generation** — Gemini 3.5 Flash-Lite in development and GPT-OSS 120B through Groq for public mode.
- **Sentiment** — FinBERT scores headline wording using positive probability minus negative probability. New scores come from manual imports.
- **Event classification** — Fine-tuned DeBERTa-v3-base with PyTorch and LoRA for 13 categories in an offline experiment. The dashboard uses rule-based categories.

## Evaluation

| Development check | Result |
| --- | --- |
| Target headline in top five, 40 queries | Keyword 27/40 · BGE 40/40 · Hybrid 40/40 |
| Offline guardrails | 40/40 attacks blocked · 0/10 benign prompts blocked |
| DeBERTa validation | 0.8901 macro-F1 on 669 weakly labeled synthetic examples |

Queries came from known headlines. These checks measure development cases and leave live answer quality and real-world classifier performance open.

## Setup

Use Python 3.12 in a virtual environment.

```bash
git clone https://github.com/andrewlebi/Phoenix.git
cd Phoenix
python -m pip install -r requirements.txt
python tests/run_checks.py
python -m streamlit run app.py
```

Try “What do the volume bars mean?” without keys. For development, copy [.env.example](.env.example) to `.env` and configure the services you use. Stored research needs a populated [PostgreSQL database](migrations) and [reader configuration](src/phoenix/database/connection.py). The CPU install excludes the separate CUDA training environment.

## Disclaimer

Phoenix is a noncommercial educational project. It offers no personalized financial advice, price forecasts or trade execution. Coverage may be incomplete or delayed. Verify answers against the linked sources. The assistant cannot read live TradingView values.

## License

[MIT](LICENSE) © 2026 andrewlebi. Third-party data, models and widgets retain their own terms.
