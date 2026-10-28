-- PostgreSQL 18 names a NOT NULL constraint after its column, and 0002's rename kept the old name.
ALTER TABLE chunks RENAME CONSTRAINT chunks_kilt_page_id_not_null TO chunks_source_doc_id_not_null;
