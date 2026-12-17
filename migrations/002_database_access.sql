DO $roles$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'phoenix_reader') THEN
        CREATE ROLE phoenix_reader LOGIN;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'phoenix_writer') THEN
        CREATE ROLE phoenix_writer LOGIN;
    END IF;
END
$roles$;

REVOKE ALL ON public.tickers, public.articles, public.article_tickers
    FROM PUBLIC, phoenix_reader, phoenix_writer;

DO $api$
DECLARE
    api_role text;
BEGIN
    FOR api_role IN SELECT rolname FROM pg_roles
        WHERE rolname IN ('anon', 'authenticated', 'service_role')
    LOOP
        EXECUTE format(
            'REVOKE ALL ON public.tickers, public.articles, public.article_tickers FROM %I',
            api_role
        );
    END LOOP;
END
$api$;

GRANT USAGE ON SCHEMA public TO phoenix_reader, phoenix_writer;
GRANT SELECT ON public.tickers, public.articles, public.article_tickers
    TO phoenix_reader, phoenix_writer;
GRANT INSERT, UPDATE ON public.tickers, public.articles, public.article_tickers
    TO phoenix_writer;

ALTER TABLE public.tickers ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.articles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.article_tickers ENABLE ROW LEVEL SECURITY;

CREATE POLICY read_tickers ON public.tickers FOR SELECT TO phoenix_reader USING (true);
CREATE POLICY read_articles ON public.articles FOR SELECT TO phoenix_reader USING (true);
CREATE POLICY read_links ON public.article_tickers FOR SELECT TO phoenix_reader USING (true);

CREATE POLICY write_tickers ON public.tickers TO phoenix_writer USING (true) WITH CHECK (true);
CREATE POLICY write_articles ON public.articles TO phoenix_writer USING (true) WITH CHECK (true);
CREATE POLICY write_links ON public.article_tickers TO phoenix_writer USING (true) WITH CHECK (true);
