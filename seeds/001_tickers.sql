INSERT INTO tickers (symbol, name, asset_type, exchange)
VALUES
    ('NVDA', 'NVIDIA Corporation', 'stock', 'NASDAQ'),
    ('MSFT', 'Microsoft Corporation', 'stock', 'NASDAQ'),
    ('AAPL', 'Apple Inc.', 'stock', 'NASDAQ'),
    ('JPM', 'JPMorgan Chase & Co.', 'stock', 'NYSE'),
    ('SPY', 'State Street SPDR S&P 500 ETF Trust', 'etf', 'NYSE Arca'),
    ('QQQ', 'Invesco QQQ Trust, Series 1', 'etf', 'NASDAQ')
ON CONFLICT (symbol, exchange) DO NOTHING
RETURNING *;