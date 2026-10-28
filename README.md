# service

A retrieval-augmented question-answering API over English Wikipedia that cites its sources and
judges each citation, with the evaluation harness it is measured by. The design is in
[docs/DESIGN.md](docs/DESIGN.md) and the decisions behind it in [docs/adr/](docs/adr/).

## Quickstart

1. Install uv, the version this repository is built and tested with:

   ```sh
   curl -LsSf https://astral.sh/uv/0.12.18/install.sh | sh
   ```

2. Copy `.env.example` to `.env` and fill it in. Locally, `DATABASE_URL` is
   `postgresql://app:${APP_DB_PASSWORD}@127.0.0.1:5432/baseweight` and `OWNER_DATABASE_URL` is
   `postgresql://postgres:${POSTGRES_PASSWORD}@127.0.0.1:5432/baseweight`, each after the
   password it names, since a reference to a key set later in the file reads as empty.
   `CORS_ORIGINS` names the origins that may call the API, comma-separated.
3. Then, in order:

   ```sh
   make setup     # install the locked dependencies
   make up        # Postgres, the OpenTelemetry Collector and a local Langfuse, via compose
   make migrate   # apply ops/migrations to the local database
   make fetch     # stream the KILT knowledge source once and keep the pages the index needs
   make ingest    # parse, chunk and store them
   make index     # embed every chunk through the hosted API, then build the HNSW and GIN indexes
   make serve     # the API on http://127.0.0.1:8000
   ```

4. Ask it something:

   ```sh
   curl -s http://127.0.0.1:8000/v1/chat -H 'Content-Type: application/json' \
     -d '{"query": "Which piece did Ludwig van Beethoven publish in 1801 that was dedicated to Count Moritz von Fries?"}'
   ```

`make test` runs the tests that need no database, network or paid call, and `make smoke` exercises
every route of a running service. Traces reach the local Langfuse at `http://127.0.0.1:3000`.

Every provider URL, `LLM_BASE_URL`, `EMBEDDING_ENDPOINT` and `RERANKER_BASE_URL`, is refused unless
it is https; plain http is accepted only for a loopback address written as an IP and reached
without a proxy. The local inference paths compose publishes are therefore
`http://127.0.0.1:11434/v1` for Ollama (`--profile cpu`) and `http://127.0.0.1:8000/v1` for vLLM
(`--profile gpu`, with `make serve PORT=8001` beside it). Anyone who writes `localhost` there is
refused. The service also refuses to start on a model with no price on record, as a model served
locally under its own name has none.

## Why it is built this way

- **English only.** The corpus is KILT's English Wikipedia, and the BM25 arm parses the index and
  every query with Postgres's `english` stemmer and stop words, so other languages are neither
  served nor measured.
- **Single-tenant, with row-level security already in the schema.** The demo serves one read-only
  corpus and keeps nothing per visitor, but the tables that would hold a tenant's data carry
  `tenant_id` under forced row-level security from the first migration, so a later tenant cannot
  read another's rows through a forgotten filter.
- **A pinned OpenTelemetry schema reference.** The GenAI semantic conventions are still in
  development and have renamed attributes between releases, so every span names the conventions'
  commit it was written against, and the Collector rewrites renamed attributes with no code change.
- **Hosted inference.** No GPU is owned or rented for this project, so generation, judging,
  embedding and reranking run on Groq's and DeepInfra's APIs. That is a constraint, not a choice
  made for its own sake, and it costs two things. Tail latency: from the development machine a
  query embedding took 408 ms at the median and 4,778 ms at p95, and a rerank of 50 candidates
  1,204.3 ms and 5,488.4 ms. And reproducibility: a hosted model is pinned only by provider, id and
  date, its output varies between identical calls, and the provider can change what serves an id,
  which the service checks the embedder for at every start.

Built by [Baseweight](https://baseweight.co).
