ALTER TABLE public.articles
ADD COLUMN sentiment_label TEXT CHECK (sentiment_label IN ('positive', 'negative', 'neutral')),
ADD COLUMN sentiment_positive REAL CHECK (sentiment_positive BETWEEN 0 AND 1),
ADD COLUMN sentiment_negative REAL CHECK (sentiment_negative BETWEEN 0 AND 1),
ADD COLUMN sentiment_neutral REAL CHECK (sentiment_neutral BETWEEN 0 AND 1),
ADD COLUMN sentiment_score REAL CHECK (sentiment_score BETWEEN -1 AND 1),
ADD COLUMN sentiment_model TEXT CHECK (btrim(sentiment_model) <> ''),
ADD COLUMN sentiment_analyzed_at TIMESTAMPTZ,
ADD CONSTRAINT sentiment_complete CHECK (
    num_nonnulls(sentiment_label, sentiment_positive, sentiment_negative, sentiment_neutral,
                 sentiment_score, sentiment_model, sentiment_analyzed_at) IN (0, 7)
),
ADD CONSTRAINT sentiment_consistent CHECK (
    abs(sentiment_positive + sentiment_negative + sentiment_neutral - 1) < 0.00001
    AND abs(sentiment_score - (sentiment_positive - sentiment_negative)) < 0.00001
    AND CASE sentiment_label
        WHEN 'positive' THEN sentiment_positive
        WHEN 'negative' THEN sentiment_negative
        WHEN 'neutral' THEN sentiment_neutral
    END = greatest(sentiment_positive, sentiment_negative, sentiment_neutral)
);
