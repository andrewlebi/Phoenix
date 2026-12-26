# Phoenix

Phoenix is a stock market research tool built for people getting into investing and swing trading. It brings together price charts, financial news, SEC filings, and an AI research assistant in one interactive Streamlit dashboard. Starting with four stocks and two exchange-traded funds, Phoenix groups headlines covering the same event, scores their sentiment using FinBERT, and lets you trace each point on the sentiment graph back to the stories behind it. You can also ask questions in plain English, follow up on a specific filing, or learn how to interpret the price and volume information you see alongside the conversation.

**Live App: [phoenix-insights.streamlit.app](https://phoenix-insights.streamlit.app/)**

## Features

- **Interactive Stock Dashboard** — Displays TradingView price charts, company news, SEC filings, and upcoming economic events for NVIDIA, Apple, Microsoft, JPMorgan Chase, SPY, and QQQ.
- **Multi-Agent Research Assistant** — Uses a LangGraph supervisor to route questions to five specialized agents, keeping a separate conversation history for each ticker so you can switch companies without losing your place.
- **Financial News Processing** — Standardizes article URLs and publication dates, links each article to the companies it covers, and uses 384-dimensional BGE embeddings and publication times to group related headlines.
- **Financial Sentiment Analysis** — Uses FinBERT to calculate the difference between positive and negative probabilities for each headline. Each distinct story gets one vote in the average, so ten articles covering one earnings announcement carry the same weight as one story.
- **Financial Event Classification** — Fine-tuned Microsoft’s DeBERTa-v3-base on 6,007 synthetic headlines across 13 event categories using Low-Rank Adaptation (LoRA), updating just 0.64% of the model’s parameters. This was a separate training experiment. The dashboard currently uses rule-based categories.
- **Source Attribution** — Links numbered citations directly to the supporting articles and filings. A follow-up like “What about the second filing?” uses the original filing’s accession number even if newer filings have appeared.

## Technologies Used

- Python, SQL
- Streamlit, Plotly, TradingView
- PostgreSQL, Supabase, pgvector
- PyTorch, Hugging Face Transformers, PEFT, FastEmbed
- LangGraph, LangSmith, FastMCP
- Google Gemini, Groq (GPT-OSS 120B)
- Docker, GitHub Actions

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

A search for “executive pay changes” can miss a filing titled “Changes to executive compensation.” Phoenix runs the question through two searches to handle cases like this.

1. **Keyword Search** uses PostgreSQL full-text search to find headlines containing the requested terms.
2. **Semantic Search** encodes the question with BGE-small-en-v1.5 and uses pgvector to find headlines with similar meanings.
3. **Reciprocal Rank Fusion** combines up to ten results from each search, adding `1 / (60 + rank)` for each list a headline appears in. The five highest-scoring results become the research context.
4. **Answer Generation** uses Gemini during development or GPT-OSS 120B through Groq in public mode. Python checks the returned source IDs and builds the citation links.

## Model Metrics

| Evaluation | Result |
| --- | --- |
| Keyword search Hit@5 | 27/40 (67.5%) |
| Semantic search Hit@5 | 40/40 (100%) |
| Hybrid search Hit@5 | 40/40 (100%) |
| DeBERTa macro F1-score | 0.8901 |
| Agent routing | 60/60 correct |
| Guardrail testing | 40/40 attacks blocked, 0/10 benign questions blocked |

The retrieval queries came from known headlines. DeBERTa was evaluated on 669 weakly labeled synthetic validation examples. Routing and guardrail results reflect offline development tests.

## Demo

In this example, asking **“What is the news sentiment for NVDA?”** returns an average score of **−0.29 across seven distinct stories**. The citations let you check which headlines contributed to that answer.

![Phoenix dashboard showing the NVDA news sentiment question and cited response](docs/dashboard.png)

The [interactive sentiment graph](docs/sentiment.png) shows the same one-month sample broken down by day. Select a point in the app to read the stories from that date.

## Setup

### Prerequisites

- Python 3.12
- PostgreSQL with pgvector for stored research and semantic search

### Installation

1. Clone the repository.

   ```bash
   git clone https://github.com/andrewlebi/Phoenix.git
   cd Phoenix
   ```

2. Install the dependencies in a virtual environment.

   ```bash
   python -m pip install -r requirements.txt
   ```

3. For development, copy [.env.example](.env.example) to `.env` and configure the services you use. Database-backed features require the [schema](migrations), [ticker seed](seeds), imported articles, and [reader credentials](src/phoenix/database/connection.py). Built-in financial explanations work without keys.

4. Run the offline tests and start the dashboard.

   ```bash
   python tests/run_checks.py
   python -m streamlit run app.py
   ```

## Contributing

Contributions are welcome. Feel free to open an issue, fork the repository, or submit a pull request.

## License

This project is under the MIT License. See the [LICENSE](LICENSE) file for details.

## Disclaimer

Phoenix was developed for educational and portfolio purposes only and is intended for noncommercial use. It does not provide investment advice, forecast prices, or execute trades. Data may be delayed or incomplete. Sentiment measures headline wording. Verify answers against the original sources. Third-party data, models, and widgets retain their own terms.

## Acknowledgments

- [TradingView](https://www.tradingview.com/) provides the interactive price charts.
- [SEC EDGAR](https://www.sec.gov/edgar/search/) and the [Federal Reserve](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) provide filings and monetary policy information.
- [BAAI](https://huggingface.co/BAAI/bge-small-en-v1.5), [ProsusAI](https://huggingface.co/ProsusAI/finbert), and [Microsoft](https://huggingface.co/microsoft/deberta-v3-base) provide the pretrained models used for retrieval, sentiment analysis, and event classification.
