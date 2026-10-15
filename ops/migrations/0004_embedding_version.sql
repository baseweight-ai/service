ALTER TABLE chunks ADD COLUMN embedding_version text;

WITH completed AS (
    SELECT encode(sha256(convert_to(
        '{"chunker_version":"1","embedding_model":"Qwen/Qwen3-Embedding-0.6B",'
        || '"embedding_precision":"float32",'
        || '"embedding_revision":"97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"}',
        'UTF8'
    )), 'hex') AS embedding_version
)
UPDATE chunks
SET embedding_version = completed.embedding_version,
    index_version = encode(sha256(convert_to(
        '{"embedding_version":"' || completed.embedding_version || '",'
        || '"hnsw_ef_construction":64,"hnsw_ef_search":100,"hnsw_m":16}',
        'UTF8'
    )), 'hex')
FROM completed
WHERE chunks.index_version = '8fc19d04bc88a24db0fc4766cece43f3cccb9ddb87d492f4b7388463b2035f31'
    AND chunks.embedding IS NOT NULL;
