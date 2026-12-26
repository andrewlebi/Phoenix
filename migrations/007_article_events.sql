ALTER TABLE public.articles
    ADD COLUMN event_label text CHECK (event_label IN (
        'earnings_guidance', 'analyst_ratings', 'product_launch', 'deals_partnerships',
        'legal_regulatory', 'leadership_insiders', 'capital_actions', 'conflict_geopolitics',
        'trade_tariffs', 'rates_economy', 'politics_government', 'technology_breakthrough',
        'general_news'
    )),
    ADD COLUMN event_confidence double precision CHECK (event_confidence BETWEEN 0 AND 1),
    ADD COLUMN event_model text CHECK (btrim(event_model) <> ''),
    ADD COLUMN event_analyzed_at timestamptz,
    ADD CONSTRAINT event_prediction_complete CHECK (
        num_nonnulls(event_label, event_confidence, event_model, event_analyzed_at) IN (0, 4)
    );

CREATE FUNCTION public.invalidate_article_event() RETURNS trigger
LANGUAGE plpgsql SET search_path = pg_catalog AS $$
BEGIN
    NEW.event_label := NULL;
    NEW.event_confidence := NULL;
    NEW.event_model := NULL;
    NEW.event_analyzed_at := NULL;
    RETURN NEW;
END;
$$;

CREATE TRIGGER invalidate_article_event BEFORE UPDATE OF headline ON public.articles
FOR EACH ROW WHEN (OLD.headline IS DISTINCT FROM NEW.headline)
EXECUTE FUNCTION public.invalidate_article_event();
