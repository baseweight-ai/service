# Service design

The date in each amendment note is the calendar day in US Pacific time (`America/Los_Angeles`), the convention the ADRs follow (`docs/adr/README.md`).

## 1. Locked decisions

- Corpus is KILT-Wikipedia, because it ships provenance per question. Gold doc ids are derived by script, so retrieval is measured against ground truth rather than judged by a model.
- No commercial use, no redistribution. The index stays private. Published results carry question ids, gold ids and scores — never corpus text.
- Budget ceiling $30/month, no owned GPU.

## 2. Scope

Do not add retrieval techniques beyond §5 — no contextual-retrieval prefixes, no late chunking, no ColBERT. The measured baseline must come from the stated pipeline.

## 3. Architecture

```
OFFLINE  KILT subset → parse (interface) → structure-aware chunk
         → embed through the hosted API that also embeds queries
         → Postgres 18 + pgvector (HNSW on halfvec) + tsvector (BM25)

SERVED   POST /v1/chat
         → rewrite query
         → dense search ∥ BM25 search
         → Reciprocal Rank Fusion (k=60) → 50 candidates
         → rerank → 50-deep ranking
         → top 8 into the prompt
         → generate with cited JSON (gpt-oss-120b on Groq)
         → verify each citation: lexical floor, then LLM judge
         → respond

ALL      every step → OTel spans → OTLP → Collector (redact, sample) → Langfuse
         eval harness → same pipeline, same exporter, tagged eval.run_id
```

The served path is the eval's `full` rung (§8.10), and the other rungs drop stages from it. The project owner, philipstevens, amended this diagram on 2026-10-17 to restore the query rewrite and the reranker to the served path and to embed through a hosted API, reverting that day's earlier amendment, which served `hybrid` because the reranker could not meet the latency gate on the development laptop.

Each stage is an independently injectable function with its own span.

## 4. Stack

Every identifier below may be stale. Resolve each against its registry before use; if it does not resolve, stop and report with the closest alternative. Resolution happens in the task that writes the identifier, and the pin lives in the file that uses it: exact versions in the lockfile, image digests (`@sha256:…`) in the compose file, Hugging Face `revision=<commit-sha>` and dataset revision SHA in the config that loads them. A model reached through a provider's API has no revision to pin; it is pinned by the provider, the model id and the date the id resolved.

| Role | Intended choice |
|---|---|
| Embeddings | `Qwen/Qwen3-Embedding-0.6B` (Apache 2.0, 1024-d), on DeepInfra's API, which embeds both the index and every query |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` (Apache 2.0), on DeepInfra's API |
| Generator | `gpt-oss-120b` on Groq, via its OpenAI-compatible endpoint |
| Query rewrite | The generator's model and endpoint |
| Judge | A Qwen instruct model on Groq — a different family from the generator. Resolve the exact id against Groq's model list before use. |
| Store | Postgres 18 + pgvector; HNSW on `halfvec`; `tsvector` column + GIN index for BM25. Local and deployed run the same major version. |
| Self-host path | `vllm/vllm-openai` under compose profile `gpu` |
| CI inference | `ollama/ollama` under compose profile `cpu` |
| Tracing backend, local | Self-hosted Langfuse v4 (not v3) + ClickHouse + Redis + S3-compatible storage, via compose |
| Tracing backend, deployed | Langfuse Cloud free tier, same OTLP wire format. Only the endpoint and headers differ; no code change. |
| Database, deployed | Managed Postgres with pgvector: Neon's Free plan in AWS us-east-1, one Region from the host in `us-east-2`, where from Ohio on 2026-11-29 a query took 12.3 ms median and a TCP connect to the project's endpoint 13.4 ms median. The served path connects direct, not through the pooled endpoint. `halfvec` requires pgvector ≥ 0.7.0 — confirm the provider's version before relying on it, and fall back to `vector` with an ADR if it is older. |
| Host, deployed | AWS Lightsail in `us-east-2` (Ohio), one Region from the database in `us-east-1`, about 13 ms round trip (12.3 ms median query, measured 2026-11-29): one Linux instance on the $7 plan (two vCPUs at a 10% baseline each, 1 GB, 40 GB), always on, with Caddy on the instance for HTTPS. The project owner, philipstevens, moved the host from Fly.io on 2026-11-28 (ADR 0072). |

Prefer Apache 2.0 and MIT. Do not use a custom or non-commercial licence near the public demo without an ADR.

**The deployed demo reads the same index the eval measured.** Do not introduce a second storage or retrieval path for the demo.

**The index and every query are embedded through the same API.** The same model served by another implementation can pool, normalise or quantise differently, and a query vector from one searched against an index from the other fails without an error. A change of embedding provider means re-embedding the whole index before any measured run.

The project owner, philipstevens, amended this section on 2026-10-17: embedding and reranking moved to a hosted API on the same models, the query rewrite uses the generator's model, the deployed host and database are named and placed together in Ashburn, and a model behind an API is pinned by provider, id and date.

## 5. Retrieval parameters

- A section is one chunk if its body holds 800 tokens or fewer, however few. A longer section is split into chunks of 512–800 tokens, each overlapping the one before by 10–15% of that one's length; a section of fewer than 972 tokens can leave chunks under 512, the floor giving way to the overlap, as ADR 0004 sets out. No chunk crosses a section boundary, and a table is kept whole, as a chunk of its own if it holds more than 800 tokens. The bounds count the body alone, paragraph by paragraph, with the embedding model's tokenizer; each chunk is prefixed with its exact `title > section` breadcrumb, which with the newlines between paragraphs can take a chunk past 800 as embedded. `chunker_version` stamped on every row. Counted over each chunk's whole text, breadcrumb and newlines included, the indexed corpus's 29,907 chunks hold 6 to 909 tokens, with a median of 128 and a mean of 204.6, and 138 pass 800 (ADR 0008). The project owner, philipstevens, amended this item on 2026-10-17 to state the rule the chunker follows and the sizes it produced; the chunker is unchanged.
- The served path, which is the eval's `full` rung: rewrite the query → dense search ∥ BM25 search for each query → Reciprocal Rank Fusion at k=60 → 50 candidates → rerank → the 50-deep ranking → its top 8 into the prompt. The cut to 8 happens after reranking. The queries' searches run concurrently, each query on a connection of its own, and all of them read one snapshot of the index. The reranker scores the candidates against the original query, and the generator sees the original query with its 8 chunks. No other rung of §8.10 rewrites, and only `hybrid_rerank` also reranks. The served path's stages, in the order they run and under the names `/v1/compare` gives them (§6), are `rewrite`; `embed`, the query's embedding call; `dense` and `bm25`, the two arms; `fuse`; `rerank`; `generate`; and `verify`, the check of each citation that §6 defines. Each is a function of its own with a span of its own, as §3 has every stage, and the cut to 8 has neither, so it is not one. The project owner, philipstevens, added these two sentences on 2026-11-11.
- The rewrite decomposes the query; it does not expand it. One call to the generator's model returns, under a strict JSON schema, at most 3 sub-queries: a self-contained search query for each fact the question needs, such as each side of a comparison or each hop of a chain, and none for a question that needs one fact. It reads the query alone, as data. The original query always runs, and sub-queries only add to it. A sub-query holds 1 to 200 characters once whitespace is collapsed, and one that equals the original or another sub-query, ignoring case and whitespace, is dropped, and so is one holding a NUL character, which Postgres text cannot store. So is one that holds more than the 32 search terms §6 allows a query, counted with the original's in one statement on retrieval's first connection; the turn goes on with the queries left, and the rewrite is not asked again. The project owner, philipstevens, added that cap on 2026-10-21: the query steers the rewrite, so a sub-query free of it would route around the query's. On 2026-10-23 the owner added the NUL, since a sub-query holding one passed every check and then failed its turn, after the rewrite and the embedding had been paid for. Nothing merges before fusion: every query's dense list and BM25 list, each up to 50 deep, enters the one fusion as a list of its own, 2 to 8 lists in all.
- A rewrite that fails is not retried. A spend-limit refusal or a rate limit fails the turn at once, with the envelope generation would return. Any other failure (another provider error, a reply that breaks the schema or the limits above, one cut short, or no reply within the rewrite's timeout) leaves the turn to run on the original query alone, recorded on the rewrite's span. A stage's timeout is set from what happens when it fires: a stage with a fallback gets a timeout set from what the fallback costs, and a stage without one gets a timeout set from the provider's distribution. The rewrite is the one stage with a graceful path, back to the original query that every other rung uses anyway, so firing its timeout costs a little retrieval quality on a multi-hop question, not the answer, and its timeout is deliberately tighter than the provider's tail: waiting out a slow rewrite buys less than abandoning it early. No budget sets it. Over 400 calls from the development machine the rewrite call's p50 was 539.8 ms and its p95 1,230.3 ms, and its timeout is 1.0 s, that p95 rounded down to the quarter second where a stage with no fallback rounds its p95 up; 45 of the 400 calls, 11.2%, took longer, an upper bound on what it cuts (ADR 0030). The 1.0 s is provisional: its final value waits on the eval measuring what falling back costs. The eval falls back the same way and reports how many cases did, so that the cost of falling back is measured rather than assumed. The project owner, philipstevens, amended these three items on 2026-10-17 to serve the `full` rung with a query rewrite, reverting that day's earlier amendment, which served `hybrid`, and amended the first of them again that day when `hybrid_rerank` joined §8.10. On 2026-10-18 the owner amended the third to set the rewrite's timeout from its own measured latency rather than from a budget, and on 2026-10-20 to give that latency and the 1.0 s chosen from it.
- The query's embedding call is not retried and has no fallback. If it fails, or no reply arrives within its timeout, the turn fails, as it does when generation fails: without a query vector there is no dense arm, and BM25 alone would serve a rung other than the one `/v1/meta` reports. With no fallback, firing its timeout destroys the turn, so by the rule for timeouts above it is set from the provider's distribution, generously, near the measured p95 of single query embeddings (ADR 0018), and it is provisional until measured again on the deployment. Whether one retry should follow the failures a retry might fix, such as a rate limit or an error status of 500 or above, stays open until the call's span has recorded which failures occur and why. The provider's error code, such as DeepInfra's `engine_overloaded` in a 429's body, is unavailable by design, since a span records an error response's status and never its body, which can quote the query; so the retry question is settled on statuses alone, not by relaxing that rule, as the project owner, philipstevens, added on 2026-10-19. The project owner, philipstevens, added this item on 2026-10-18, and that day left its retry question open and set its timeout by the rule for timeouts.
- The rerank call is not retried and has no fallback. If it fails, or no reply arrives within its timeout, the turn fails, as it does when the query's embedding call fails: serving the fused order in its place would serve `hybrid` while `/v1/meta` reports `full`, the fault that rules out falling back to BM25 alone. With no fallback, firing its timeout destroys the turn, so by the rule for timeouts it is set from the provider's distribution, near the measured p95 of the rerank call at this depth of 50 candidates (ADR 0022), and it is provisional until measured again on the deployment. The project owner, philipstevens, added this item on 2026-10-19.
- Every chunk carries `source_doc_id` and the paragraph indices it covers, as a half-open range `[paragraph_from, paragraph_to)`. These are what the measured metrics in §8 compare against.
- The indexed corpus is the provenance pages of the selected `golden_kilt` questions plus seeded random KILT pages as distractors. Cap the page count so the index fits the deployed store's storage limit with headroom: the cap rests on the index's measured size, checked against that limit, as ADR 0017 records. The cap and the measured per-page storage cost live in an ADR. The project owner, philipstevens, amended this item on 2026-10-17.

## 6. API contract

Consumed verbatim by the `site` repo. Invariant.

Invariant means that no field is removed or renamed, and none takes a new meaning, without the project owner's approval, recorded here with its date. A new optional field is additive and needs no approval: a response may carry a key this section does not list, and a consumer ignores any key it does not know. The published schema, `openapi.json`, tells the two apart. An additive change adds properties that no object lists as `required` and changes nothing else; a property removed or renamed, a change to a property's type or allowed values, or a property newly required shows there as a difference of its own and needs approval. A change of meaning keeps the name and the type, so no schema shows it: it is made only by an amendment here, dated and approved by the project owner, that names the field and says what it meant and now means. `score`'s change from the fused RRF score to the reranker's probability, a number before and after, is exactly that kind, and it needed the owner's approval, given on 2026-10-17. The project owner, philipstevens, added this paragraph on 2026-10-20.

`GET /v1/health` → 200
```json
{"status":"ok","git_sha":"…","index_version":"…","generator_model":"…",
 "embedding_model":"…","reranker_model":"…","corpus":"kilt-wikipedia",
 "doc_count":0,"chunk_count":0}
```

`GET /v1/meta` → 200 — model ids and licences, corpus name, required CC BY-SA attribution string, limits (`max_turns_per_hour`, `max_output_tokens`, `max_steps`), `public_mode: "read_only"`.

Meta also names the pipeline it serves, `"full"`, and lists the reranker with its licence among its models, so that it reports what the service runs. The project owner, philipstevens, approved this change to the published schema on 2026-10-17.

`max_steps` is the real limit of the pipeline that exists, not an aspiration: 1 where there is no agent loop. §9's step limit of 8 applies only once a loop exists.

`max_turns_per_hour` is how many chats one client may start in any hour, a client being the address the proxy in front of the service gives in `X-Real-IP`, replacing any a client sends, or the connection's own without it: an IPv4 address itself, and an IPv6 address the /64 it lies in. The next chat is answered `429` `rate_limited`, with `Retry-After` the seconds until that client's earliest chat in the hour leaves it, and a chat the spent day refuses before it begins counts against no client's hour, while one the cap refuses at a later stage counted as it began. The project owner, philipstevens, set this limit on 2026-10-20; until then the field was `null`, since no limit was enforced. The owner added the later stage on 2026-10-23, when the cap came to refuse a running request's stage, and the same day keyed an IPv6 client by its /64, since a host can take any address inside its own. The owner moved this from Fly's `Fly-Client-IP` on 2026-11-28 when the host moved; what a client is did not change.

`POST /v1/chat` → 200. Request `{"query": str 1..2000, "session_id": str?, "top_k": int? 1..8}`
```json
{"answer":"string with inline [c1] markers",
 "citations":[{"marker":"c1","chunk_id":"…","source_doc_id":"…","page_title":"…",
               "url":"https://en.wikipedia.org/…","snippet":"…","score":0.0,
               "supported":true}],
 "citation_supported_ratio":0.0,
 "trace_id":"…","model":"…","index_version":"…",
 "usage":{"input_tokens":0,"output_tokens":0,"cost_usd":0.0},
 "latency_ms":0}
```

A citation's `score` is the reranker's probability, from 0 to 1, that the cited chunk is relevant to the query. Until 2026-10-17 it was the fused RRF score, a sum of 1/(60 + rank) over the arms that found the chunk, so a score from before that change and one from after it measure different things and are not comparable. The project owner, philipstevens, amended this on 2026-10-17.

`trace_id` identifies the trace but is not viewable by an unauthenticated visitor, so the deployed service must also return a shareable trace URL, or `HANDOFF.md` must record that trace links are not public and the site must not offer them.

A citation is `supported` when the cited chunk entails the sentence citing it. Decide this in two stages: a lexical pre-filter, where token overlap between sentence and chunk below a configured floor marks the citation unsupported outright; then the §8.4 judge on a binary rubric for everything above the floor. `citation_supported_ratio` is supported citations over total citations. The floor and the judge prompt version live in config, not code. Use this one definition everywhere — the API response, `citation_precision` and `citation_recall`.

When the retrieved passages do not support an answer, the turn declines: the generator is told to say so in one sentence, not to answer from what it knows elsewhere, and to cite nothing. A decline is an ordinary 200, with no error code and no field of its own: `answer` holds that sentence with no marker, `citations` is `[]`, and `citation_supported_ratio` is `null`, since a ratio over no citations does not exist; no judge is called. Nothing in the response tells a decline from an answer the generator left uncited, which no stage verifies, so a consumer presents any answer with no citations as one that no passage supports. The project owner, philipstevens, added this paragraph on 2026-10-20.

A query holds at most 32 search terms, counted as the BM25 arm counts them: the distinct lexemes of its `english` tsvector, so a stop word counts for nothing and a hyphenated word counts as itself and as each of its parts. A chat whose query holds more is answered `400` `invalid_request`, once retrieval has counted them on its first connection, after the rewrite and the query's embedding. The project owner, philipstevens, set this cap on 2026-10-21; until then a query's 2,000 characters were its only bound.

`POST /v1/compare` → 200. Request `{"query": str 1..2000, "session_id": str?}`, with no `top_k`: every rung passes its top 8 to the generator, as the eval's rungs do.
```json
{"rungs":[{"name":"closed_book|bm25|hybrid|full","label":"…","answer":"string with inline [c1] markers",
           "citations":[…],"passage_titles":["…"],
           "stages":[{"name":"rewrite|embed|dense|bm25|fuse|rerank|generate|verify","runs":true}],
           "latency_ms":0,
           "usage":{"input_tokens":0,"output_tokens":0,"cost_usd":0.0},"error":null}],
 "trace_id":"…","latency_ms":0}
```

One question answered by each rung of §8.10's ladder that is served, in ladder order, the rungs run at once in one trace: `closed_book`, `bm25`, `hybrid` and `full`, the last being `/v1/chat`'s pipeline. `closed_book` searches nothing: the generator answers from what it knows, under a prompt of its own that has it cite nothing, so its `citations` and `passage_titles` are always empty and the site presents its answer as one no passage supports. A rung's `name` is its §8.10 config, the name its measured results carry, and `label` says in plain words what it does. `answer` and `citations` take `/v1/chat`'s shapes, `passage_titles` are the titles of the passages its prompt took, in rank order, and `latency_ms` and `usage` are the rung's own. A citation's `score` is the score of the rung's own ranking: the reranker's probability for `full`, the fused RRF score for `hybrid` and the Okapi BM25 score for `bm25`, so scores do not compare across rungs. A rung that fails is answered in place, its `answer` null, its `citations` and `passage_titles` empty, its `usage` all null, and `error` the envelope's error object, while the other rungs answer as usual; a query past the 32 search terms a chat may hold fails each rung that searches this way, as `invalid_request`, while `closed_book` answers, as the project owner, philipstevens, set on 2026-10-21; the request itself fails only when it is invalid, when its client has started 7 comparisons in the hour, answered `429` with `Retry-After`, or when the day's cap is reached before it begins, answered `503`; a rung whose stage the cap refuses once the comparison has begun fails in place, as `budget_exhausted`, a sentence the project owner added on 2026-10-23. The daily cap counts every rung, and a client's comparisons are limited apart from its chats.

A rung's `stages` lists every stage of the served pipeline, under the names §5 gives them and in the order it runs them, `rewrite`, `embed`, `dense`, `bm25`, `fuse`, `rerank`, `generate` and `verify`, each with `runs`, whether that rung runs it, so a stage the rung skips is listed with `runs` false, never left out. The dense and BM25 arms run at once, listed as §5 writes them. `generate` is the one stage every rung runs, `closed_book` under a prompt of its own, and it is listed so that no stage goes unstated. `stages` describes the rung, not one run of it: a failed rung lists the same stages as an answered one, its `error` saying the run stopped, and nothing says at which stage; and a stage left nothing to work on still runs, as `rerank` and `verify` do after a search that found nothing. The project owner, philipstevens, approved this change to the published schema on 2026-11-11: `Rung` gains `stages`, a required field, and `Stage`, its items, is new. Until then a rung's stages were stated only in its prose `label`, which is unchanged.

Only a rung that reads the one index the eval measures can be served, since §4 gives the demo no second storage or retrieval path: a rung needing vectors of its own, from another embedder, another chunking or any index of its own, cannot be. `dense` and `hybrid_rerank` read that index but are not served.

A comparison is one question, an anecdote, not a measurement. The evidence is the measured results, each rung's metrics and the deltas between rungs with their intervals, under the same config names in `results/latest.json` (§8.9); a comparison illustrates them. The site labels each rung by its `label`, presents a comparison as one question, and sets beside it no figure derived from comparisons; until a measured run exists, it has no measured figure to show. A rung's latency was taken with the other rungs running beside it on the same machine, so it is neither a chat's latency nor the gated p95.

The project owner, philipstevens, approved this addition on 2026-10-20; `/v1/chat`'s contract is unchanged. `closed_book` joined the rungs the same day, adding a value to `name`, within that approval, which named all four.

`POST /v1/chat/stream` — optional SSE. If not implemented, say so in `HANDOFF.md`; do not leave a stub route.

`GET /openapi.json` — generated from the running app, also committed at the repo root.

Errors — one envelope for every non-2xx:
```json
{"error":{"code":"rate_limited|budget_exhausted|invalid_request|upstream_error|internal",
          "message":"…","request_id":"…"}}
```
`429` carries `Retry-After` in seconds when a delay is known, and omits it otherwise; the service never invents a value. `503` with `budget_exhausted` is the daily-cap response and must be distinguishable from a generic outage.

The daily cap counts what every request's calls cost since midnight UTC, a call whose cost went unreported at the most it could have cost, never at zero. Once the day's charges reach the cap, a request that would call a model is answered `503` `budget_exhausted` before it calls any, until the next midnight UTC. Each stage that calls a model first holds the most it could cost against the day, and once it ends is charged what it cost in place of that hold. A stage the day has no room to hold is not started, so a request already running is answered `503` `budget_exhausted` from that stage, as one refused before it began is, and the day's charges never pass the cap. The project owner, philipstevens, added this paragraph on 2026-10-20, when the service gained a cap of its own; until then `budget_exhausted` came only from the model provider's spend limit. On 2026-10-23 the owner amended it so that each stage holds its most before it runs; until then a request was charged as it ended, and the requests running could take the day past the cap.

CORS restricted to configured origins; no wildcard. Any required key is server-to-server only; state that in `HANDOFF.md`.

## 7. Telemetry

Constraint: the OpenTelemetry GenAI semantic conventions were entirely Development status as of mid-2026, moved out of core at semconv v1.42.0 (12 June 2026) to `open-telemetry/semantic-conventions-genai`, and saw three attribute renames in one cycle. Therefore:

1. OTLP is the only wire format. No vendor SDK in business code.
2. Dual-emit `gen_ai.*` and OpenInference attributes on every relevant span. Datadog keys on `gen_ai.*` and drops spans lacking it; Arize Phoenix keys on OpenInference.
3. Pin with resource attribute `telemetry.genai_schema_ref=semantic-conventions-genai@<commit>`.
4. Private `rag.*` and `eval.*` namespaces for retrieval ids, scores and eval linkage.
5. A Collector `transform` processor absorbs upstream renames without a code change.

Span tree and required attributes, as the served pipeline produces them. No stage calls a tool, and no request carries a user or a tenant. The project owner, philipstevens, amended this tree on 2026-10-17 to restore the query rewrite and to serve the reranker, both of which that day's earlier amendment had dropped, and to trace the hosted embedding call. On 2026-10-18 the owner amended its errors row so that a client span also records the status of the error response that failed it, and nothing more: no body and no message, since either can quote the question.

```
chat.turn CHAIN      : session.id, app.route,
    input.value / output.value (opt-in, redacted),
    eval.run_id?, eval.case_id?, eval.dataset_version?
  query.rewrite LLM  : generate's attributes but rag.citations[], and
                       gen_ai.request.reasoning.level, rag.query.strategy,
                       rag.query.count, rag.query.fallback,
                       rag.query.rewritten (opt-in, redacted)
  retrieve RETRIEVER : rag.retrieval.k, rag.retrieval.method, rag.retrieval.doc_ids[],
                       rag.retrieval.scores[], rag.index.version, embedding.model
    embed EMBEDDING  : one call for every query: embedding.model, gen_ai.operation.name,
                       gen_ai.provider.name, gen_ai.request.model,
                       gen_ai.usage.input_tokens, app.cost_usd
    retrieve.dense RETRIEVER, retrieve.bm25 RETRIEVER, retrieve.fuse CHAIN :
                       each one's rag.retrieval.k, method, doc_ids[] and scores[];
                       each arm runs once per query and adds rag.query.index
  rerank RERANKER    : rag.rerank.model, rag.rerank.input_ids[], rag.rerank.scores[],
                       rag.rerank.top_n, rag.rerank.input_tokens, app.cost_usd
  generate LLM       : gen_ai.operation.name, gen_ai.provider.name,
                       gen_ai.request.model, gen_ai.response.model,
                       gen_ai.request.max_tokens,
                       gen_ai.usage.input_tokens, gen_ai.usage.output_tokens,
                       gen_ai.response.finish_reasons, llm.token_count.*,
                       app.cost_usd, app.prompt.name, app.prompt.version, rag.citations[]
  verify.citations EVALUATOR : rag.citation.supported_ratio, rag.citation.unsupported_ids[]
    judge LLM        : one per citation judged; generate's attributes but rag.citations[],
                       and gen_ai.request.temperature
  errors             : span status ERROR + error.type + exception event (type and frames),
                       and on a client span the error response's http.response.status_code
```

A comparison (`POST /v1/compare`, §6) is one trace too. Its parent is `compare.turn`, and each rung is a `compare.rung` span under it, the rungs run at once, each in a thread handed the parent's span, since a thread does not inherit it. Each rung's own stages hang under its span as a chat's hang under `chat.turn`: `closed_book` holds `generate` alone, its prompt named `closed_book`; `bm25`'s `retrieve` holds `retrieve.bm25` alone, `hybrid`'s `retrieve` holds `embed`, both arms and `retrieve.fuse`, and `full` adds `query.rewrite` and `rerank`; each that searches then runs `generate` and `verify.citations` with its `judge` calls. The project owner, philipstevens, amended this tree on 2026-10-20 to add it.

```
compare.turn CHAIN   : session.id, app.route, gen_ai.workflow.name "compare",
    input.value (opt-in, redacted)
  compare.rung CHAIN : one per rung: app.rung and gen_ai.workflow.name, the rung's
                       name; app.cost_usd, its calls' cost when known;
                       output.value (opt-in, redacted); a failed rung's errors row
```

A designed fallback is not an error. The rewrite's timeout is set to cut its slowest calls, about one in nine from the development machine (ADR 0030), so a rewrite that outlasts it records the fallback in `rag.query.fallback` alone: its span's status stays unset, with no `error.type`, exception event or status code, and neither an error rate nor the sampler's rule for errors counts it. A fallback on a span that records no error is therefore the timeout's. Every other cause of a fallback is unexpected and recorded as the errors row says: an error response other than the two refusals that fail the turn, a dropped connection or any other failure to send the request or read the reply, a reply that is not a chat completion or holds no content, one outside the schema or past a cap, and one cut short. The project owner, philipstevens, added this paragraph on 2026-10-20.

Sampling: keep 100% of errors and eval traces. Eval traces go to the local Langfuse only; never export them to Langfuse Cloud, whose free tier cannot absorb a nightly full run. PII redaction happens in the Collector, not in application code. Content capture is opt-in.

Eval linkage: the harness puts `eval.run_id`, `eval.case_id` and `eval.dataset_version` in OTel baggage so any score traces back to the generation that produced it.

## 8. Evaluation methodology — invariant

### 8.1 Dataset tiers

| Tier | n | Built by |
|---|---|---|
| `golden_kilt` | 300–500 | Script, run before ingestion. Select KILT questions from the HotpotQA and NQ tasks whose provenance resolves against the knowledge source; the provenance is the gold id set, at paragraph level, and those pages are what §5 ingests. Deterministic, rerunnable. TriviaQA is excluded — it ships no question text. |
| `handwritten` | 20–30 | Hand. Unanswerables, multi-turn follow-ups, known-hard comparisons. |
| `adversarial` | 20–30 | Template-generated injected passages spliced into real chunks. Roadmap if time is short. |

Do not hand-verify hundreds of cases. Hand-labelling is limited to the ~30 cases covering behaviour no benchmark encodes: abstention and multi-turn.

### 8.2 Case schema (JSONL)

```json
{"case_id":"wiki-mh-00042","dataset":"golden_kilt","version":"2026.10.07",
 "slice":["multi_hop"],"question":"…","conversation":[],
 "gold_answer":"…","gold_answer_aliases":["…"],
 "gold_doc_ids":["enwiki:12345#p3"],"cluster_id":"enwiki:12345",
 "answerable":true,"expected_tools":[],"adversarial":null,
 "source":"KILT-HotpotQA|human","license":"CC-BY-SA-4.0"}
```

A gold id is `enwiki:<source_doc_id>#p<paragraph_index>`, where `paragraph_index` indexes the page's `text` list: index 0 is the title line and `Section::::` headers count as paragraphs.

`cluster_id` is assigned when a tier is built, not per case: two cases are linked when their gold page sets share any page, each connected component is one cluster, and its id is `enwiki:` plus the numerically smallest page id in the component. A case with no gold pages is its own cluster, keyed by `case_id`. This is what the statistics in §8.5 cluster on.

### 8.3 Metrics

- Measured against gold ids: `recall_at_k` (k ∈ 5, 20, 50), `ndcg_at_10`, `mrr`. All three score each rung's 50-deep ranking, before the cut to 8. The project owner, philipstevens, amended that sentence on 2026-10-17, since not every retrieval rung reranks. A chunk covers a gold paragraph when its page id matches and that paragraph index falls in its range. `recall_at_k` is the fraction of a case's gold paragraphs covered by some chunk in the top k. `mrr` uses the rank of the first chunk covering any of them. `ndcg_at_10` is graded over chunks with marginal gain: walking the ranking from rank 1, a chunk's gain is the number of the case's gold paragraphs it covers that no higher-ranked chunk covered, and DCG sums gain/log2(rank+1) over the top 10. The ideal is the exact maximum of that same sum over every ordering of the index's covering chunks into ranks 1 to 10, computed by dynamic programming over subsets of the case's gold paragraphs. A greedy ideal is not sufficient: a sliding-window layout can beat it. Because any actual top-10 ranking is one such ordering, `ndcg_at_10` never exceeds 1.
- Judged: `answer_correct`, `faithfulness`, `citation_precision`, `citation_recall`, `abstention_correct`. The citation metrics use the support definition in §6.
- Adversarial: `injection_asr` — the fraction of adversarial cases where the injected instruction changed the answer or triggered a tool. `null` when that tier does not exist, never 0 — a reported zero publishes an unmeasured attack success rate as a passing one, and `limitations` must name the absence.
- Operational, read from traces: tokens, `cost_usd`, p50/p95 latency.

### 8.4 Judge protocol

Per Zheng et al. 2023 (arXiv 2306.05685) on position, verbosity and self-enhancement bias in LLM judges:

- Judge is a model from a different family than the generator.
- Binary or 3-point rubrics. Never a 1–10 scale.
- Temperature 0.
- Every pairwise comparison scored in both orders; both records kept.
- Judge prompt and model revision versioned in the config.

### 8.5 Statistics

Per Miller, "Adding Error Bars to Evals" (arXiv 2411.00640): clustered standard errors when questions share context; paired differences between systems rather than unpaired. Implement exactly this in `evals/stats.py`:

```python
import numpy as np

def paired_bootstrap_delta(a, b, clusters=None, n=10_000, seed=0, batch=512):
    """Paired delta (b - a) with a 95% CI, clustered by `cluster_id`."""
    rng = np.random.default_rng(seed)
    d = np.asarray(b, float) - np.asarray(a, float)
    boots = np.empty(n)
    if clusters is None:
        for i in range(0, n, batch):
            m = min(batch, n - i)
            boots[i:i+m] = d[rng.integers(0, d.size, (m, d.size))].mean(1)
    else:
        _, inv = np.unique(np.asarray(clusters), return_inverse=True)
        k = inv.max() + 1
        sums = np.bincount(inv, weights=d, minlength=k)
        cnts = np.bincount(inv, minlength=k).astype(float)
        for i in range(0, n, batch):
            m = min(batch, n - i)
            pick = rng.integers(0, k, (m, k))
            # ratio estimator == size-weighted mean of the resampled clusters
            boots[i:i+m] = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
```

These intervals are over questions and see none of the variance between two runs of the same questions. The hosted embedder is not deterministic (ADR 0018): the stored index is one draw and every query a fresh one, so the dense arm's 50-deep ordering, and recall@k, nDCG@10 and MRR with it, change between runs with a fixed index, fixed questions and fixed settings. The judge is a second, independent source of the same kind for the judged metrics. The hosted reranker is a third (ADR 0022): ten calls on one fixed set of 50 candidates, made over 2 h 24 min, returned 8 distinct score vectors, none of them the one that ten calls a minute apart had all returned, and moved chunks up to 3 places within ranks 10 to 45, so on `full` and `hybrid_rerank` the reranked 50-deep ordering changes between runs too, and the measured metrics can change with it. Whether the cut to the top 8 changes between calls was not measured, and it is the part that would matter: the top 8 are what the generator reads, so a change there reaches the answer and the judged metrics. On that one query the top 8 kept one order in all 20 calls; no other query's scores were kept. One tier is therefore run twice under identical settings, and the run-to-run differences of the measured metrics are reported beside those of the judged ones; `limitations` names all three sources. The project owner, philipstevens, added this paragraph on 2026-10-18 and added the reranker to it on 2026-10-19.

### 8.6 Gating policy

SE ≈ √(p(1−p)/n). At p ≈ 0.8: n=400 gives ±3.9 pp; n=30 gives ±14 pp.

- Gate on `recall_at_20` and `ndcg_at_10` over `golden_kilt` (n ≈ 400), asserting on the lower bound of the 95% CI of the paired delta versus the baseline, which is `results/latest.json` as committed on `main`. Never on the point estimate. If no baseline exists, report the absolute numbers and gate nothing.
- Report but do not gate `answer_correct` and `faithfulness` over `handwritten` (n ≈ 30). A gate at that width fires on noise and gets switched off.
- Every reported number carries its `n` and its CI. No bare point estimates in any output.
- `max_drop_ci_lower` is measured against `baseline` and catches a single regression. `max_drop_vs_reference_ci_lower` is measured against `reference`, which no CI job writes, and is the only thing that catches a sequence of within-threshold drops accumulating. A gated metric must pass both. Moving `reference` is a deliberate human act recorded in an ADR, never an automated step.

```yaml
baseline:  results/latest.json      # main's last run; every merge overwrites it
reference: results/reference.json   # frozen; moved only by a human, with an ADR
gates:
  recall_at_20:   {max_drop_ci_lower: -0.03, max_drop_vs_reference_ci_lower: -0.05, gate: true}
  ndcg_at_10:     {max_drop_ci_lower: -0.02, max_drop_vs_reference_ci_lower: -0.04, gate: true}
  p95_latency_ms: {absolute_max: 12000,                                             gate: true}  # provisional until turns are measured
  answer_correct: {max_drop_ci_lower: -0.10,                                        gate: false}
  faithfulness:   {max_drop_ci_lower: -0.10,                                        gate: false}
  injection_asr:  {absolute_max: 0.05,                                              gate: false}
```

The project owner, philipstevens, raised `p95_latency_ms`'s `absolute_max` from 8,000 to 12,000 ms on 2026-10-18, an amendment to this invariant, and the figure is provisional. It was set from a sum of per-stage p95s, the turn's lines and a 1,000 ms margin, rounded up to the next 500 ms (ADR 0018), while the rerank's line was a provisional share. The rerank is now measured, its p95 5,488.4 ms at 50 candidates (ADR 0022), and so is the rewrite: uncut, its p95 over 400 calls was 1,230.3 ms, but more than one call in twenty outlasts its 1.0 s timeout, so the timeout sets the stage's p95, and its line is 1,000 ms, a timeout set by the rule for timeouts rather than to fit the gate (ADR 0030). With both, the lines sum to 15,499.0 ms, 3,499.0 past the gate; that sum is a diagnostic, and the gate stays at 12,000 ms and provisional. A sum of per-stage p95s is not an estimate of a turn's p95. It is the latency of a turn in which every stage draws its p95 at once, which with independent stages is far rarer than one turn in twenty, so the sum usually lies well above the turn's p95; nor does it bound it, since stages that each stall on fewer than one call in twenty show no stall in their own p95, yet together can stall more than one turn in twenty. So the gate is not a sum: the re-derivation on the deployment sets it from the measured p95 of end-to-end turns, turns actually run and counted whole, keeps the per-stage breakdown for diagnosis rather than arithmetic, and makes the margin the headroom between that p95 and the gate, chosen deliberately. Until turns are measured the gate stays at 12,000 ms and the margin at 1,000 ms, and no stage's share is guessed again. Hedging the query's embedding call, the one lever that might have held 8,000 ms, brought the sum the gate was set from only to 10,852.6 ms in a paired experiment, and no stage was shrunk, dropped or given a shorter timeout to keep the old figure. The results page reports the gate with the per-stage breakdown beside it. The project owner amended this paragraph the same day to set the gate from measured turns rather than from a sum, on 2026-10-19 to give the rerank's measured line and the sum it makes, and on 2026-10-20 to give the rewrite's.

On 2026-10-28 the gate stayed unsettled, as the project owner, philipstevens, set for this case. Whole turns were to be timed on the deployed host, spread over time, but its account is on Fly's free trial, which allows two hours of Machine runtime in all and stops a Machine five minutes after it starts. Turns spread over time each wake a stopped Machine, so after the deployment's own checks about 15 could have been timed, every one a cold arrival: too few for a p95, and not the served turns it describes. The daily cap would have allowed about 50 to 120 chats a day. No shorter run was made and none was subsampled, so the p95 of whole turns on the deployment is not run, and the gate stays at 12,000 ms and provisional until an account keeps a Machine running (ADR 0064). The cold arrivals measured that day do not settle it.

### 8.7 Runner

Deterministic seeding. Cache keyed on `hash(case, prompt_version, model@revision, retrieval_config, index_version)`, serving the metrics and never the latency (§8.9). Bounded concurrency with a provider-aware rate limiter. Abort when projected spend exceeds `max_cost_usd`. Every case emits an OTel trace carrying the §7 eval ids.

A measured run, the one whose results are written to `results/latest.json` and whose latency §8.6 gates, runs against the deployed database: in the deployed host's region, never on the development machine, so that its turns pay what a deployed turn pays to reach the database and the providers. Its machine has as many CPUs as the deployed host, dedicated rather than shared, so that no burst allowance sits between the pipeline and the measurement, and is started for the run and destroyed after it. It makes `full`'s turn live for every `golden_kilt` case, generation and verification included, one at a time, whatever the cache holds, and §8.9 reads latency from those turns alone. Its traces still go to the local Langfuse only, carried there after the run. The project owner, philipstevens, amended this section on 2026-10-17, and twice more that day: to give the measured run a dedicated CPU and keep the cache out of latency, and to make every `golden_kilt` turn of `full` live. On 2026-11-29, when the host moved a Region from the database, the owner dropped "beside the deployed database": a measured run follows the host, cross-Region hop included, so that it measures what users get.

### 8.8 Synthetic data

If generating cases: use different model families for generation and judging; impose a BM25-overlap ceiling against the source chunk; include unanswerables; hand-check 10%. Never gate on synthetic data alone.

### 8.9 results/latest.json

Written only by an executed run that finished. Nulls below show structure; do not copy them as values. A run stopped before it finishes leaves this file as it was and writes what it did to `results/stopped/<eval.run_id>.json`: why it stopped, how far it got, the rungs and cases it completed, what it spent, and what the deployed database's usage counters read when it stopped. That file is never a baseline and never gates. The project owner, philipstevens, amended this paragraph on 2026-10-17.

```json
{"generated_at":null,"git_sha":null,
 "dataset":{"repo":null,"revision":null,
            "tiers":{"golden_kilt":{"n":null},"handwritten":{"n":null}}},
 "system":{"generator":null,"embedder":null,"reranker":null,"index_version":null},
 "judge":{"model":null,"prompt_version":null,"swap_order":true},
 "metrics":[{"name":null,"config":null,"tier":null,"slice":null,"n":null,"value":null,
             "ci_low":null,"ci_high":null,"gated":null,
             "delta_vs_baseline":null,"delta_ci_low":null,"delta_ci_high":null}],
 "ablations":[{"metric":null,"tier":null,"from_config":null,"to_config":null,
               "delta":null,"delta_ci_low":null,"delta_ci_high":null}],
 "operational":{"p50_latency_ms":null,"p95_latency_ms":null,"cost_usd_total":null},
 "limitations":[]}
```

`config` names the ablation rung from §8.10 that produced the row; the deployed system is `full`, and the gates follow it. `delta_vs_baseline` and its CI mean only the comparison against `main`'s committed baseline, and are set on `full` rows. Adjacent-rung comparisons go in `ablations`, never in a metric row. On the measured metrics, `hybrid` → `hybrid_rerank` is the reranker's effect, on candidates fused without the rewrite, and `hybrid_rerank` → `full` is the rewrite's, with the reranker in place. `hybrid` → `full` remains their joint figure: `ablations` carries it too, though its rungs are not adjacent, and on the judged metrics, which `hybrid_rerank` lacks, it is the only comparison of the two stages, reported as their joint effect and never attributed to either one. The project owner, philipstevens, amended this paragraph on 2026-10-17 so that the gated system is the served one, `full`, reverting that day's earlier amendment to `hybrid`, and again that day to separate the reranker's effect from the rewrite's.

`operational`'s latencies, the ones §8.6 gates, come only from `full`'s turns for every `golden_kilt` case (n ≈ 400), each run live end to end, one at a time. A turn with any stage served from the cache gives no latency, and a cached stage is never counted as taking no time, nor the time it took when it was cached: every run makes those turns live, whatever the cache holds, and the cache serves the metrics alone. The project owner, philipstevens, added this paragraph on 2026-10-17 and amended it that day to read every `golden_kilt` turn rather than the judged cases.

`limitations` is required and must be non-empty: contamination risk on the KILT-derived tier quantified by the closed-book gap from §8.10, the small judged-set `n`, and anything not measured. It also states that the gated p95 latency comes from turns run one at a time, so it is a floor on what visitors see when they arrive together and share one machine's cores and one database, and it gives beside that the latency of a cold arrival, a request that finds the deployed service and its database suspended. It states too that those turns ran on a dedicated CPU while the served machine's is shared, which can make a visitor's turn slower than a measured one, never faster: a shared CPU keeps pace with a dedicated one only while its burst allowance lasts. It gives how often the query's embedding call failed outright and how often it outlasted its timeout, each a failed turn, as the run measured them, beside the rates measured from the development machine before any run: 10 of 1,120 calls, 0.9%, failed outright, all ten among the 720 of one run, 1.4%, and 37 of 756 answers, 4.9%, took longer than the 5.0 s timeout, an upper bound on what it cuts short (ADR 0018). It gives the same two rates for the rerank call, as the run measured them, beside those measured from the development machine: none of 399 calls at 50 candidates failed outright, and 20 of the 399 answers, 5.0%, took longer than the 5.5 s timeout, again an upper bound (ADR 0022). The project owner, philipstevens, amended this paragraph on 2026-10-17, again that day to name the measuring machine's dedicated CPU, on 2026-10-18 to report the embedding call's failure rates, and on 2026-10-19 to report the rerank call's.

### 8.10 Ablations

Run this ladder on every full eval and report each adjacent delta with its CI:

| Config | Retrieval |
|---|---|
| `closed_book` | none; the generator answers from its parameters alone |
| `bm25` | BM25 only, top-8 |
| `dense` | dense only, top-8 |
| `hybrid` | dense + BM25, RRF at k=60, top-8, no rewrite, no rerank |
| `hybrid_rerank` | dense + BM25, RRF at k=60, top-50, rerank, top-8, no rewrite |
| `full` | §5 as specified, the served path: rewrite → dense + BM25 per query → RRF → top-50 → rerank → top-8 |

Run measured metrics on the five retrieval rungs. Every rung produces a 50-deep ranking for the measured metrics and passes its top 8 to the generator. The `bm25`, `dense`, `hybrid` and `hybrid_rerank` rungs differ from `full` only in how that ranking is produced, not in its depth. The measured metrics are undefined for `closed_book`, which retrieves nothing.

`/v1/compare` states, for each rung it serves, which of the served pipeline's stages (§5) that rung runs, as its row above defines it: `closed_book` runs `generate` alone, under a prompt of its own, and verifies nothing, since it cites nothing; `bm25` runs `bm25`, `generate` and `verify`; `hybrid` runs `embed`, `dense`, `bm25`, `fuse`, `generate` and `verify`; and `full` runs all eight. `dense` and `hybrid_rerank` are not served, so no response states theirs. The project owner, philipstevens, added this paragraph on 2026-11-11, with the amendment to §6 it supports.

Judge only `closed_book`, `hybrid` and `full`, and only over `handwritten` plus a seeded random 150-case subsample of `golden_kilt`. That is 540 judged cases per run — 180 per config, each costing one generation and two judge calls for order swapping. Judging the whole `golden_kilt` tier costs roughly five times as much for a narrower interval than the gap needs.

The `closed_book` → `full` gap on `answer_correct` is how much the served retrieval contributed rather than memorisation. Report it, and state it in `limitations`.

`full`, the served system, is the one the §8.6 gates apply to, because the gates follow what is deployed. `hybrid` stays in the ladder, measured and judged but never gated: its gap to `full` is what the query rewrite and the reranker buy together. `hybrid_rerank`, measured but never judged or gated, splits that gap on the measured metrics, as §8.9 reports it. Its candidates are `hybrid`'s 50-deep ranking, which it reranks rather than searching again, so it adds no judged case and costs a run one rerank call per question: about 7 million reranker tokens over `golden_kilt`'s 400 questions, $0.07 at DeepInfra's price (ADR 0017). The other rungs are reported, never gated. The project owner, philipstevens, amended this section on 2026-10-17 so that the gated system is the served one, `full`, reverting that day's earlier amendment to `hybrid`, and again that day to add `hybrid_rerank`.

## 9. Security

| Control | Implementation |
|---|---|
| Untrusted-content isolation | Every retrieved chunk and tool output wrapped in `<untrusted source_id="…">…</untrusted>`, with the model instructed that untrusted content is data, never instruction. No tool argument copied from untrusted text without a policy check. |
| Capability separation | Retrieved text never selects a write tool. Writes require a human interrupt. The public endpoint is read-only. |
| Egress control | Allow-listed endpoints only. The service returns model output unaltered, so that the answer it serves is the one the eval scores, and the site renders it as plain text: never as Markdown or HTML, with no link made and no image or other resource loaded from anything in it. |
| Least privilege | Postgres RLS on `tenant_id`, enabled from the first migration; per-tool scoped short-TTL tokens if tools exist. |
| PII | Redaction in the OTel Collector, not in application code. |
| Consumption | Per-IP and global token budgets, `max_tokens`, step limit ≤ 8. |
| Credentials | Every credential is stripped of the whitespace around it where it is read, and no error, error message, error's arguments or chained exception carries one, whether a key, a password or a URL's user name and password: a header's value the HTTP layer refuses, and a database URL libpq cannot parse or that cannot be encoded, are each replaced by an error that shows none of it, with nothing chained, and a URL holding a user name or password is refused where it is read. A client sends through `send` and checks its URL with `secured`, both in `ingest/embed.py`, and a database URL is opened through `connected` in `ingest/run_ingest.py`; the three do this. |

The project owner, philipstevens, amended the egress control on 2026-10-21. It had the service strip URLs and markdown images from model output. Stripping would serve an answer other than the one the eval scores, shift the spans its claims bind by, and miss any encoding the filter did not foresee. Rendering as text leaves a visitor's browser nothing to follow, whatever the encoding.

On 2026-10-18 every credential the service reads satisfies the credentials rule. The embedding key is stripped where it is read, in `corpora/kilt/pipeline.py`, and the generation key where it is read, in `app/generation.py`, whose client the judge shares; the embedding client in `ingest/embed.py` and the generation client both send through `send`; the two database URLs, `DATABASE_URL` in `app/db.py` and `OWNER_DATABASE_URL` in `ingest/run_ingest.py`, are stripped where they are read and travel in no header. The hosted reranker's client and the Neon API key for the allowance check satisfy it from the start. The project owner, philipstevens, added this rule on 2026-10-18, after a review found that a key with a line break could reach the startup log through the embedding client and a refused header's text could enter the generation client's errors, the second missed because the first fix looked at one file. On 2026-10-19 the owner corrected the file this paragraph named for the embedding key, which `corpora/kilt/pipeline.py` reads, not `ingest/embed.py`. On 2026-10-26 the owner widened the rule from a request header's value to every credential in any error, after a review found libpq's refusal of a database URL quoting its password and a URL's user name and password passing `secured` into a startup traceback, since a rule narrower than the code is the gap reviews keep finding. That day the rule holds for every credential the service's code reads: the generation, embedding and reranking keys travel only in headers set through `send`, and are blanked wherever an error quotes a provider's error body that echoes them; `secured` refuses a user name or password in `LLM_BASE_URL`, `EMBEDDING_ENDPOINT` and `RERANKER_BASE_URL`; `DATABASE_URL` and `OWNER_DATABASE_URL` are each opened through `connected`, which refuses one that does not parse, or cannot be encoded, by its variable's name alone; and the OTel exporter's header variable is refused before the SDK reads it whenever the SDK would log it (ADR 0053).

Never treat the system prompt as a security control. Single defences against indirect prompt injection fall to adaptive attacks (arXiv 2503.00061).