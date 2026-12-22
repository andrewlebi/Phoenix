DO $access$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_extension e
        JOIN pg_namespace n ON n.oid = e.extnamespace
        WHERE e.extname = 'vector' AND n.nspname = 'extensions'
    ) THEN
        GRANT USAGE ON SCHEMA extensions TO phoenix_reader, phoenix_writer;
    END IF;
END
$access$;
