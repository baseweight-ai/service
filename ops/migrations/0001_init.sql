CREATE EXTENSION IF NOT EXISTS vector;

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app') THEN
        CREATE ROLE app LOGIN NOSUPERUSER NOBYPASSRLS;
    END IF;
END
$$;

CREATE TABLE documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY
);

CREATE TABLE chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kilt_page_id text NOT NULL,
    paragraph_from integer NOT NULL,
    paragraph_to integer NOT NULL,
    chunk_index integer NOT NULL,
    text text NOT NULL,
    embedding halfvec(1024) NOT NULL,
    tsv tsvector NOT NULL,
    embedding_model text NOT NULL,
    embedding_revision text NOT NULL,
    index_version text NOT NULL,
    chunker_version text NOT NULL,
    source_sha256 text NOT NULL,
    CONSTRAINT chunks_paragraph_range CHECK (0 <= paragraph_from AND paragraph_from < paragraph_to)
);

CREATE TABLE eval_runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id text NOT NULL
);

-- Present but unused.
CREATE TABLE memories (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id text NOT NULL
);

GRANT SELECT ON documents, chunks TO app;
GRANT SELECT, INSERT, UPDATE, DELETE ON eval_runs, memories TO app;

ALTER TABLE eval_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE eval_runs FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON eval_runs
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

ALTER TABLE memories ENABLE ROW LEVEL SECURITY;
ALTER TABLE memories FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON memories
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));
