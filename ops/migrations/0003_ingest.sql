ALTER TABLE documents
    ADD COLUMN source_doc_id text NOT NULL,
    ADD COLUMN title text NOT NULL,
    ADD CONSTRAINT documents_source_doc_id_key UNIQUE (source_doc_id);

ALTER TABLE chunks
    ALTER COLUMN embedding DROP NOT NULL,
    ALTER COLUMN embedding_model DROP NOT NULL,
    ALTER COLUMN embedding_revision DROP NOT NULL,
    ALTER COLUMN index_version DROP NOT NULL,
    ADD CONSTRAINT chunks_source_doc_id_chunk_index_key UNIQUE (source_doc_id, chunk_index);
