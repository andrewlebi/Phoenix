ALTER TABLE articles
ADD COLUMN embedding VECTOR(384),
ADD COLUMN embedding_model TEXT,
ADD COLUMN embedded_at TIMESTAMPTZ;