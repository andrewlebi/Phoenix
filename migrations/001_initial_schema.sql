CREATE TABLE IF NOT EXISTS tickers(
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    symbol TEXT NOT NULL,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL CHECK(
        asset_type IN ('stock', 'etf')
    ),
    exchange TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(symbol, exchange)
);

CREATE TABLE IF NOT EXISTS articles(
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    headline TEXT NOT NULL,
    url TEXT UNIQUE NOT NULL,
    publisher TEXT NOT NULL,
    published_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS article_tickers(
    article_id BIGINT NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    ticker_id BIGINT NOT NULL REFERENCES tickers(id) ON DELETE RESTRICT,
    PRIMARY KEY (article_id, ticker_id)
);
