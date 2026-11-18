-- The service's role may read the chunks but not their TOAST table, which holds the text-search
-- vectors BM25 scores and which only its owner may read into the buffer cache. This function runs
-- as that owner, takes no argument and names its relations by id, so it reads that table and its
-- index and nothing else, and no schema on its fixed search path is one another role can write.
CREATE FUNCTION public.prewarm_chunks_toast() RETURNS bigint
    LANGUAGE sql
    SECURITY DEFINER
    SET search_path = pg_catalog, pg_temp
AS $$
    SELECT coalesce(sum(public.pg_prewarm(toast.relation)), 0)::bigint FROM (
        SELECT reltoastrelid::regclass AS relation FROM pg_class
        WHERE oid = 'public.chunks'::regclass AND reltoastrelid <> 0
        UNION ALL
        SELECT i.indexrelid::regclass FROM pg_index AS i
        JOIN pg_class AS c ON i.indrelid = c.reltoastrelid
        WHERE c.oid = 'public.chunks'::regclass
    ) AS toast
$$;

REVOKE ALL ON FUNCTION public.prewarm_chunks_toast() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.prewarm_chunks_toast() TO app;
