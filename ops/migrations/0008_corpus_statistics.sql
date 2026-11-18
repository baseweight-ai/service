-- BM25's corpus statistics, which the index build stores for each corpus it stamps and the
-- service reads rather than computes. A corpus is keyed by its lowest chunk's index version and
-- its lowest and highest chunk ids: the version hashes the build's configuration, not the corpus,
-- and a reingest keeps it, but chunk ids are never reused.
CREATE TABLE corpus_statistics (
    index_version text NOT NULL,
    first_chunk bigint NOT NULL,
    last_chunk bigint NOT NULL,
    chunks bigint NOT NULL,
    mean_length double precision NOT NULL,
    PRIMARY KEY (index_version, first_chunk, last_chunk)
);

GRANT SELECT ON corpus_statistics TO app;

-- The corpus already built, its statistics computed once here as the index build computes them,
-- a chunk's length being its lexemes counted with repeats.
INSERT INTO corpus_statistics (index_version, first_chunk, last_chunk, chunks, mean_length)
SELECT (SELECT index_version FROM chunks ORDER BY id LIMIT 1), min(id), max(id), count(*),
    coalesce(avg(coalesce((SELECT sum(cardinality(u.positions)) FROM unnest(tsv) AS u), 0)), 0)
        ::float8
FROM chunks
HAVING count(*) > 0 AND count(index_version) = count(*) AND count(DISTINCT index_version) = 1;
