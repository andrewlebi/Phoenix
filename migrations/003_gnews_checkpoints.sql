CREATE TABLE IF NOT EXISTS public.gnews_checkpoints (
    ticker_id BIGINT REFERENCES public.tickers(id) ON DELETE CASCADE,
    query TEXT NOT NULL,
    processed_through TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (ticker_id, query)
);

ALTER TABLE public.gnews_checkpoints ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.gnews_checkpoints FROM PUBLIC;

GRANT SELECT, INSERT, UPDATE ON public.gnews_checkpoints TO phoenix_writer;
CREATE POLICY writer_checkpoints ON public.gnews_checkpoints
    TO phoenix_writer USING (true) WITH CHECK (true);
