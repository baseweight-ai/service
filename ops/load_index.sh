#!/bin/sh
# Copies the local compose database's documents, chunks and corpus statistics into the database
# NEON_DATABASE_URL names, in one transaction that also builds there the search indexes the local
# tables hold. The rows go as pg_dump writes them, so every embedding arrives as it was stored, and
# a digest of every row and of every embedding's bytes is compared on both sides afterwards.
set -eu
cd "$(dirname "$0")/.."
env_file=${ENV_FILE:-.env}
test -r "$env_file" || { echo "load_index: cannot read $env_file" >&2; exit 1; }

# The URL is taken from the env file alone, so one exported in the shell from other work cannot
# send the load somewhere else. It stands on psql's command line inside the container while it runs.
compose() { env -u NEON_DATABASE_URL docker compose -f ops/compose.yaml --env-file "$env_file" "$@"; }

load=$(cat <<'EOF'
set -eu
fail() { echo "load_index: $*" >&2; exit 1; }
test -n "${NEON_DATABASE_URL:-}" || fail "set NEON_DATABASE_URL (see .env.example)"
case $NEON_DATABASE_URL in *-pooler.*) fail "NEON_DATABASE_URL names a pooled endpoint; a load connects direct" ;; esac
# psql's refusal of a URL libpq cannot parse quotes it, password and all, so pg_isready parses it
# first with its message thrown away; status 3 is that refusal.
status=0; pg_isready -q -d "$NEON_DATABASE_URL" >/dev/null 2>&1 || status=$?
test "$status" -ne 3 || fail "libpq cannot parse NEON_DATABASE_URL; its value is not shown, since it can hold a password"
src() { psql -X -q -tA -v ON_ERROR_STOP=1 -U postgres -d baseweight "$@"; }
dst() { psql -X -q -tA -v ON_ERROR_STOP=1 -d "$NEON_DATABASE_URL" "$@"; }
dst -c '\echo load_index: writing to :USER@:HOST::PORT/:DBNAME'

here=$(src -c 'SHOW server_version_num'); there=$(dst -c 'SHOW server_version_num')
test $((here / 10000)) -eq $((there / 10000)) \
	|| fail "the managed database runs PostgreSQL $((there / 10000)) and the local one $((here / 10000))"
halfvec='SELECT coalesce((SELECT CASE WHEN string_to_array(extversion, $$.$$)::int[] >= $${0,7,0}$$ THEN $$ok$$ ELSE extversion END FROM pg_extension WHERE extname = $$vector$$), $$none$$)'
case $(dst -c "$halfvec") in
	ok) ;;
	none) fail "the managed database has no vector extension; run make migrate against it" ;;
	*) fail "the managed database runs pgvector $(dst -c "$halfvec"), and halfvec needs 0.7.0 or later" ;;
esac
applied='SELECT coalesce(string_agg(name || $$ $$ || sha256, $$,$$ ORDER BY name), $$$$) FROM migrations.applied'
test "$(src -c "$applied")" = "$(dst -c "$applied")" \
	|| fail "the managed database has not had the local migrations applied; run make migrate against it"
built='SELECT count(*) > 0 AND count(embedding) = count(*) AND count(index_version) = count(*) AND count(DISTINCT index_version) = 1 FROM public.chunks'
test "$(src -c "$built")" = t || fail "the local index is not built: every chunk needs an embedding and one index version"
stored='SELECT EXISTS (SELECT FROM public.corpus_statistics s WHERE (s.index_version, s.first_chunk, s.last_chunk) = (SELECT (SELECT index_version FROM public.chunks ORDER BY id LIMIT 1), min(id), max(id) FROM public.chunks))'
test "$(src -c "$stored")" = t || fail "the local corpus has no statistics stored under its key; run make index"
# Read with no search path, so each definition names its operator class's schema: the dump's
# stream empties the path before the definitions run.
searching='SELECT pg_get_indexdef(x.indexrelid) || $$;$$ FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am a ON a.oid = i.relam WHERE x.indrelid IN ($$public.documents$$::regclass, $$public.chunks$$::regclass) AND a.amname <> $$btree$$ ORDER BY 1'
unqualified='SET search_path = $$$$'
indexes=$(src -c "$unqualified" -c "$searching")
case $indexes in *"USING hnsw"*"USING gin"*) ;; *) fail "the local chunks hold no HNSW and GIN indexes to copy" ;; esac

# psql ends a COPY at the end of its input, so a dump cut short would load part of the corpus; the
# transaction commits only once the whole stream, its last line, has arrived.
started=$(date +%s)
{
	printf '%s\n' 'BEGIN;' 'LOCK TABLE public.documents, public.chunks, public.corpus_statistics IN ACCESS EXCLUSIVE MODE;' \
		'DO $do$ BEGIN IF EXISTS (SELECT FROM public.documents) OR EXISTS (SELECT FROM public.chunks) THEN RAISE EXCEPTION $$the managed database already holds a corpus; empty documents and chunks there first$$; END IF; END $do$;' \
		'DO $do$ DECLARE found regclass; BEGIN FOR found IN SELECT x.indexrelid::regclass FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am a ON a.oid = i.relam WHERE x.indrelid IN ($$public.documents$$::regclass, $$public.chunks$$::regclass) AND a.amname <> $$btree$$ LOOP EXECUTE format($$DROP INDEX %s$$, found); END LOOP; END $do$;' \
		'TRUNCATE public.documents, public.chunks, public.corpus_statistics;'
	pg_dump -U postgres -d baseweight --data-only --table=public.documents --table=public.chunks --table=public.corpus_statistics
	printf '%s\n' "$indexes" 'ANALYZE public.documents, public.chunks;' 'COMMIT;'
} | dst >/dev/null
loaded=$(date +%s)

digest='SELECT (SELECT count(*) || $$ documents $$ || md5(string_agg(md5(d::text), $$$$ ORDER BY d.id)) FROM public.documents d) || $$, $$ || count(*) || $$ chunks $$ || md5(string_agg(md5(c::text), $$$$ ORDER BY c.id)) || $$, embeddings $$ || md5(string_agg(md5(halfvec_send(c.embedding)), $$$$ ORDER BY c.id)) || $$, index version $$ || min(c.index_version) || $$, statistics $$ || (SELECT coalesce(string_agg(s::text, $$ $$ ORDER BY s.index_version, s.first_chunk, s.last_chunk), $$none$$) FROM public.corpus_statistics s) FROM public.chunks c'
original=$(src -c "$digest"); copied=$(dst -c "$digest")
test "$original" = "$copied" || fail "the managed copy differs from the local one: local $original; managed $copied"
test "$indexes" = "$(dst -c "$unqualified" -c "$searching")" || fail "the managed search indexes differ from the local ones"
echo "load_index: loaded and indexed in $((loaded - started)) s, identical on both sides: $copied"
size='SELECT pg_total_relation_size($$public.documents$$) + pg_total_relation_size($$public.chunks$$)'
echo "load_index: documents + chunks with their indexes take $(dst -c "$size") bytes in the managed database"
EOF
)

compose up --wait postgres
compose exec -T -e NEON_DATABASE_URL postgres sh -c "$load"
