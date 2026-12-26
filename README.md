# Phoenix

Phoenix is a sentiment-based stock market research tool for new investors and swing traders. It brings together price charts, financial news, SEC filings, and an AI research assistant in one interactive Streamlit dashboard. Starting with four stocks and two exchange-traded funds, Phoenix groups headlines covering the same event, scores their sentiment using FinBERT, and lets you trace each point on the sentiment graph back to the stories behind it. You can also ask questions in plain English, follow up on a specific filing, or learn how to interpret the price and volume information you see alongside the conversation.

**Live App: [phoenix-insights.streamlit.app](https://phoenix-insights.streamlit.app/)**

## Features

- **Interactive Stock Dashboard** — Displays TradingView price charts, company news, SEC filings, and upcoming economic events for NVIDIA, Apple, Microsoft, JPMorgan Chase, SPY, and QQQ.
- **Multi-Agent Research Assistant** — Uses a LangGraph supervisor to route questions to five specialized agents, keeping a separate conversation history for each ticker so you can switch companies without losing your place.
- **Financial News Processing** — Standardizes article URLs and publication dates, links each article to the companies it covers, and uses 384-dimensional BGE embeddings and publication times to group related headlines.
- **Financial Sentiment Analysis** — Uses FinBERT to calculate the difference between positive and negative probabilities for each headline. Each distinct story gets one vote in the average, so ten articles covering one earnings announcement carry the same weight as one story.
- **Financial Event Classification** — Fine-tuned DeBERTa-v3-base with LoRA on 6,050 synthetic headlines across 13 categories. During imports, Phoenix saves the predicted category and confidence in PostgreSQL. The dashboard uses DeBERTa at confidence scores of 0.80 or higher and keyword rules otherwise. Each story shows which method supplied its category.
- **Source Attribution** — Links numbered citations directly to the supporting articles and filings. A follow-up like “What about the second filing?” uses the original filing’s accession number even if newer filings have appeared.

## Technologies Used

- Python
- SQL
- Streamlit
- Plotly
- TradingView
- PostgreSQL
- Supabase
- pgvector
- Docker
- PyTorch
- CUDA
- Hugging Face Transformers
- PEFT (LoRA)
- FastEmbed
- ONNX Runtime
- scikit-learn
- LangGraph
- LangSmith
- FastMCP
- Google Gemini
- Groq
- GitHub Actions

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

When you ask about a company, Phoenix uses the selected ticker and exchange to narrow the search. PostgreSQL ranks headlines by how closely the search terms appear together. Phoenix also encodes your question as a 384-dimensional vector with BGE-small-en-v1.5. Using cosine similarity, pgvector finds headlines that express the same idea in different words.

Phoenix combines the two rankings through Reciprocal Rank Fusion (RRF). By default, it takes up to ten headlines from each search and gives each article a score of `1 / (60 + rank)` for every list it appears in. A headline that ranks highly in both searches earns points from both. Phoenix keeps the five highest-scoring articles.

The research assistant uses the eligible headlines, publishers, dates, and source IDs to answer your question. Gemini handles development requests with Groq as a fallback, while public mode uses GPT-OSS 120B through Groq. Python checks the source IDs in the answer against the retrieved records and turns them into clickable citations so you can read the original articles.

## Model Metrics

| Retrieval method | Hit@5 | MRR@5 |
| --- | ---: | ---: |
| PostgreSQL keyword search | 67.5% | 0.675 |
| BGE semantic search | 100% | 1.000 |
| Hybrid search with RRF | 100% | 1.000 |

Mean Reciprocal Rank (MRR@5) averages the reciprocal rank of the first relevant result, counting misses as zero. Both BGE and hybrid search ranked a relevant headline first on all 40 development queries. The queries came from known headlines in a small collection of 86 articles.

| Event classification | Correct | Macro F1 |
| --- | ---: | ---: |
| Keyword rules | 41/52 | 0.827 |
| DeBERTa | 35/52 | 0.642 |
| DeBERTa with rule fallback | 44/52 | 0.866 |

The [event evaluation](tests/event_holdout.json) uses four newly written synthetic examples per category. Phoenix used DeBERTa for 29 examples and rules for 23. The threshold was selected on a separate 37-headline development sample. Performance on an independent, human-labeled news dataset remains unverified.

Offline tests routed 60/60 research questions correctly, blocked 40/40 adversarial prompts, and allowed all ten benign controls.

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

### Event Classification

The app reads saved predictions and can fall back to rules without model weights. To score new headlines, apply migrations through [007](migrations/007_article_events.sql) and configure the separate [training environment](requirements.txt). Set `PHOENIX_EVENT_PYTHON` to its interpreter if it lives outside `.venv/training`. The offline worker expects the pinned [base model](training/prepare.py) and a [local adapter export](training/export.py) matching the [configured version](src/phoenix/models/events.py). These files are excluded from Git.

With `src` on your Python path, run `python -m phoenix.ingestion.refresh local --source events` to backfill local records. Regular refreshes score new eligible articles automatically.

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
