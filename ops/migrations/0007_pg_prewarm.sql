-- The service reads the HNSW index into the buffer cache as it starts, since a database that has
-- just resumed holds none of it; pg_prewarm reads a relation's blocks in order, with read-ahead.
CREATE EXTENSION IF NOT EXISTS pg_prewarm;
