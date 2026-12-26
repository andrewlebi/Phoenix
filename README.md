# Phoenix

Phoenix is a sentiment-based stock market research tool for new investors and swing traders. It brings together price charts, financial news, SEC filings, and an AI research assistant in one interactive Streamlit dashboard. Starting with four stocks and two exchange-traded funds, Phoenix groups headlines covering the same event, scores their sentiment using FinBERT, and lets you trace each point on the sentiment graph back to the stories behind it. You can also ask questions in plain English, follow up on a specific filing, or learn how to interpret the price and volume information you see alongside the conversation.

**Live App: [phoenix-insights.streamlit.app](https://phoenix-insights.streamlit.app/)**

## Features

- **Interactive Stock Dashboard** — Displays TradingView price charts, company news, SEC filings, and upcoming economic events for NVIDIA, Apple, Microsoft, JPMorgan Chase, SPY, and QQQ.
- **Multi-Agent Research Assistant** — Uses a LangGraph supervisor to route questions to five specialized agents, keeping a separate conversation history for each ticker so you can switch companies without losing your place.
- **Financial News Processing** — Standardizes article URLs and publication dates, links each article to the companies it covers, and uses 384-dimensional BGE embeddings and publication times to group related headlines.
- **Financial Sentiment Analysis** — Uses FinBERT to calculate the difference between positive and negative probabilities for each headline. Each distinct story gets one vote in the average, so ten articles covering one earnings announcement carry the same weight as one story.
- **Financial Event Classification** — Fine-tuned Microsoft’s DeBERTa-v3-base on 6,007 synthetic headlines across 13 event categories using Low-Rank Adaptation (LoRA), updating just 0.64% of the model’s parameters. The classifier remains offline pending independent evaluation. The dashboard uses separate keyword rules for its event filters.
- **Source Attribution** — Links numbered citations directly to the supporting articles and filings. A follow-up like “What about the second filing?” uses the original filing’s accession number even if newer filings have appeared.

## Technologies Used

- Python
- Streamlit
- Plotly
- PostgreSQL
- pgvector
- Supabase
- PyTorch
- Hugging Face Transformers
- LangGraph
- FastMCP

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

1. **Keyword Search** — When a question calls for company news, Phoenix narrows the search to headlines linked to the selected ticker and exchange. PostgreSQL processes the search terms and ranks matching headlines based on how closely the terms appear together.

2. **Semantic Search** — BGE-small-en-v1.5 converts the question into a 384-dimensional vector. With pgvector, Phoenix compares that vector to stored headline embeddings using cosine similarity. This lets it retrieve relevant stories even when the question and headline use different wording.

3. **Reciprocal Rank Fusion (RRF)** — By default, Phoenix takes the top ten results from each search and combines them by article ID. Each ranking contributes `1 / (60 + rank)` to an article’s score. An article that ranks highly in both lists gets credit from both searches. Phoenix keeps the five highest-scoring results.

4. **Answer Generation and Citations** — Phoenix supplies the eligible headlines, publishers, publication dates, and source IDs to Gemini in development or GPT-OSS 120B through Groq in public mode. The model returns claims with source IDs. Python checks those IDs against the retrieved evidence and links each citation to the original article.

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

**Ask Phoenix** answers financial questions in plain English. In this example, a user asks how an ETF differs from a stock. The answer explains how holding a fund can change exposure to one company’s earnings.

![Ask Phoenix showing the question “How does an ETF differ from a stock?” and the complete cited answer](docs/dashboard.png)

**Headline Sentiment** shows how the tone of NVIDIA coverage changed over a month. In the app, you can switch sources, change the time range, or select a point to read the stories behind that day’s score.

![Interactive NVDA sentiment graph with a one-month range and seven scored stories](docs/sentiment.png)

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
