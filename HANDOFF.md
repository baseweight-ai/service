# Handoff to the site

What the deployed service is and how it answers, read on 2026-10-28 between 23:42 and 23:49 UTC. The allowed origins and the retry window were read again, and the compare limit observed, on 2026-11-01 from release v4 (`flyctl releases`), the service answering between 19:03 and 19:05 UTC, and the attribution read again that day from release v6, the service answering at 20:34 UTC. The schema and a comparison were read again on 2026-11-12 from release v7, the service answering between 00:56 and 00:57 UTC, and health and two comparisons on 2026-11-18 from release v8, the service answering at 04:33 UTC, and again that day from releases v9 to v12, the service answering between 17:34 and 19:55 UTC. Release v12 is what is deployed: it was built from commit `ffc4c62` with no uncommitted change, and its health reported `git_sha` `ffc4c62ddf6e2b31c22ef00810e972e4839b8067`. Between `5eedbfd`, which the reads of 2026-10-28 came from, and `ffc4c62`, `git diff` changes in the served code only the check of the origin list in `app/api.py`, the list itself in `fly.toml`, which v12's deployed configuration gives as v4's did, the attribution string read from v6, each rung's `stages` in `app/api.py` and `app/schemas.py`, read from v7, BM25's corpus statistics computed as the service starts rather than at its first search, in `app/api.py`, read from v8, and the dense search's index read into the database's cache as the service starts, in `app/api.py` and `app/retrieval.py`, with the extension `ops/migrations/0007_pg_prewarm.sql` creates, read from v9, those statistics read where the index build stores them rather than computed as the service starts, in `app/retrieval.py` and `ingest/build_index.py`, with the table `ops/migrations/0008_corpus_statistics.sql` creates, read from v10, and the whole corpus read into the database's cache as the service starts and again after a quiet spell, in `app/api.py` and `app/retrieval.py`, with the function `ops/migrations/0009_prewarm_chunks_toast.sql` creates, read from v11 and v12, so what this file reads from the earlier releases holds for v12. Each value names the command it came from, or the record it cites. UNKNOWN means a value was not established, and says why. The daily cap and the 503 bodies are taken from the code at the deployed commit, `ffc4c62`, not from a call against the deployed service, and carry that flag in bold wherever they appear; other statements read from that code say so in their text. Where a statement rests on the design rather than on a command, it says so.

## Endpoint

`https://baseweight-service.fly.dev` · Auth: none · Allowed origins: `https://www.baseweight.co`, `http://127.0.0.1:8080`

- **BASE_URL.** The hostname `flyctl status` gives the app, and the host every request below went to. It resolves to `66.241.125.157` and `2a09:8280:1::1d4:2def:0` (`dig`), both registered to Fly.io, Inc. (RDAP).
- **Auth: none.** Every request below carried no credential and was answered. The service's own credentials are Fly secrets on the server: `flyctl secrets list` names `DATABASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_ENDPOINT`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LLM_API_KEY`, `LLM_BASE_URL`, `RERANKER_API_KEY` and `RERANKER_BASE_URL`. The model providers' keys, the LLM key among them, are server-to-server only. The site sends no key and no auth header.

Allowed origins, as deployed: `https://www.baseweight.co` and `http://127.0.0.1:8080`, and no other. `flyctl config show` gives the deployed environment's entry, verbatim:

```text
"CORS_ORIGINS": "https://www.baseweight.co,http://127.0.0.1:8080",
```

- `https://www.baseweight.co` is the site. `http://127.0.0.1:8080` is a developer's copy of it, served on that machine as `python3 -m http.server 8080` serves it and opened at that address. `http://localhost:8080` is a different origin and is not listed, though the same server answers both, so a page opened at `localhost` is refused.
- Preflights for `POST /v1/compare`, sent with curl on 2026-11-01: from each listed origin, `200` with `access-control-allow-origin` naming that origin, `access-control-allow-methods: GET, POST`, `access-control-allow-headers: Accept, Accept-Language, Content-Language, Content-Type` and `access-control-max-age: 600`; from `http://localhost:8080` and from `https://baseweight.co`, `403`. On 2026-10-28 a preflight from `https://www.baseweight.co` for `POST /v1/chat` got the same `200`.
- A request with no `Origin` header, as a server sends, was served: `GET /openapi.json` below.
- Adding an origin is a redeploy. The list is `CORS_ORIGINS` under `[env]` in `fly.toml`, comma-separated, and the service reads it once, as it starts (`configured()` in `app/api.py` at the deployed commit). A new origin is a new entry there and a new release with `fly deploy`, with no change to code.
- The start is refused, and the service does not come up, if the list is empty, holds `*`, or holds an entry not written as a browser sends it: `scheme://host` in lowercase, with no path and no default port (`Settings` in the same file). Release v4 also refuses a plain `http` entry unless its host is a loopback address written as an IP, so `http://localhost:8080` cannot be listed.
- Preview deployments are not listed, and the list cannot cover them: each has a host generated per deployment, of the form `baseweight-<9 characters>-philipstevens4-4906s-projects.vercel.app`, the list matches whole origins with no wildcard, and the one tried, the latest, answered `302` to Vercel's login. `https://baseweight.vercel.app`, which serves production with no login, is not listed either (ADR 0065).
- The apex, `https://baseweight.co`, is not listed and needs no entry: on 2026-11-01 it answered `307` to the same path on `https://www.baseweight.co` for `/`, `/retrieval-service` and an unknown path, before any page loads, so a visitor who types it calls the service from www. Its preflight for `POST /v1/chat` was refused `403` on 2026-10-28. It was sent at 2026-10-28T23:44:01.694Z and answered in 0.52 s:

```http
OPTIONS /v1/chat HTTP/2
Host: baseweight-service.fly.dev
user-agent: curl/7.81.0
accept: */*
origin: https://baseweight.co
access-control-request-method: POST
access-control-request-headers: content-type
```

```http
HTTP/2 403 
date: Wed, 28 Oct 2026 23:44:00 GMT
server: Fly/366e4bf88 (2026-10-27)
content-type: application/json
content-length: 129
via: 2 fly.io, 2 fly.io
fly-request-id: 01M62ECCG1FH1A8CM82H8DJGZW-sjc

{"error":{"code":"invalid_request","message":"this origin may not call the API","request_id":"168806983e8b47b3b3b9c5a4fd008cc1"}}
```

Streaming: not implemented. `POST /v1/chat/stream` with a chat's body got `404` with `{"error":{"code":"invalid_request","message":"Not Found","request_id":"cb0e808e4d2b4d8aa66640845a0b7f9c"}}`. The deployed `openapi.json` lists no such path, so there are no event names.

Rate limits: `/v1/chat` 20 per client per hour, from a call to `/v1/meta`; `/v1/compare` 7 per client per hour, counted apart from chats, from calls on 2026-11-01, when one client's first 7 comparisons were admitted and its 8th was refused.

- A client is the address Fly's proxy puts in `Fly-Client-IP`, with an IPv6 address counted by its /64. The hour is any 3,600 s window. These come from `CLIENT_HEADER` and `CLIENT_PREFIX` in `app/api.py` and `HOUR_S` in `app/budget.py`, all at the deployed commit.
- `/v1/chat`: `GET /v1/meta` reports `limits.max_turns_per_hour: 20`, read from the limiter the route admits by.
- `/v1/compare`: from calls against the deployed service. No endpoint reports this limit, so it was counted: the first 7 comparisons one client sent release v4, which had started at 19:03:21 UTC on 2026-11-01, were each answered `200`, and its 8th was answered `429` `rate_limited` with `Retry-After: 3588`. The 7 were sent with curl and the 8th by a page's script, as Retry window below describes. The code gives the same figure: `COMPARISONS_PER_HOUR = 7` in `app/budget.py` at `ffc4c62`, from which the service builds the route's limiter at start.
- Past either limit the answer is `429` `rate_limited`. The deployed `openapi.json` describes its `Retry-After` header, an integer of seconds, as sent "always for this client's own limit, for the provider's when it gave them". A `429` can therefore come without one.
- One `429` from `/v1/chat` is on record. ADR 0064 records it on 2026-10-28: `429` `rate_limited` with `Retry-After: 3514`, what was left of the hour since that client's first chat. All the chats in that run were counted against one client although all but one sent a forged `Fly-Client-IP`, so Fly's proxy replaces a value the client sends.
- That run predates the current release. `5eedbfd`, which holds ADR 0064, was committed at 22:31:27Z and released as v3 at 22:32:37Z (`flyctl releases`). Between its parent, `acd10e4`, and `5eedbfd`, `git diff` changes nothing in `app/budget.py`, and in `app/api.py` only how the service reads its commit.
- No `429` was drawn in the check of 2026-10-28. Those from `/v1/compare` on record are 2026-11-01's, under Retry window below.

Retry window: script on a listed origin can read a `429`'s `Retry-After`, and it is the only header the service exposes. Every answer to a listed origin but a preflight carries `access-control-expose-headers: Retry-After`, and that header names nothing else, so script reads `Retry-After` beside the headers a browser hands any page, and no other.

- How it was read, on 2026-11-01 between 19:03:49 and 19:04:27 UTC: curl from the development machine spent that client's 7 comparisons of the hour, each answered `200`; then Playwright 1.59.1 opened each page below in Chromium 147.0.7727.15 and Firefox 148.0.2, from the same address, and the page's script sent `POST /v1/compare` with `fetch` and read `response.status`, `response.headers.get('Retry-After')` and the header names `response.headers` holds.
- What script read: `429` `rate_limited` on every page, with these values of `Retry-After`, the seconds until the first of that client's 7 comparisons left the hour:

| Page | Chromium 147.0.7727.15 | Firefox 148.0.2 |
|---|---|---|
| `https://www.baseweight.co/retrieval-service` | `3588` | `3579` |
| `http://127.0.0.1:8080/` | `3587` | `3575` |
| `https://baseweight.co/retrieval-service`, which landed on www | `3585` | `3570` |

- On each `429` script could read two header names, `content-type` and `retry-after`; `server`, `via` and `fly-request-id` were on the wire and read `null`. The first reading, verbatim from the probe's output: `{"status": 429, "retryAfter": "3588", "readable": ["content-type", "retry-after"], "code": "rate_limited"}`.
- The pages at www ran with Playwright's `bypassCSP`, which sets aside the page's own CSP and nothing of CORS. As the site serves it, its CSP's `connect-src` names no API host, and both browsers refused the call before it left the page.
- From `http://localhost:8080`, served by the same server as `http://127.0.0.1:8080`, the call threw `TypeError` in both browsers, its preflight refused `403`.
- ADR 0065 records the run.

Daily cap: $0.15 a day from midnight UTC, shared by both endpoints. 503 body: not observed. **The cap and both 503 bodies are from the code at the deployed commit, not from a call against the deployed service.**

- The cap, **from the code at the deployed commit, not from a call against the deployed service**: `app/budget.py` at `ffc4c62` sets `DAILY_CAP_USD = 0.15` and counts "Charges since midnight UTC", and both routes admit through that one cap in `app/api.py`. No endpoint reports the cap.
- No request here reached the cap, so none was answered `503`, and none was drawn on purpose.
- From a call: the deployed `openapi.json` describes `503` on `/v1/chat` and `/v1/compare` as "budget_exhausted: the service's daily spend cap or the model provider's spend limit is reached, which is not an outage", with the `Envelope` body below.
- The two bodies below, **from the code at the deployed commit, not from a call against the deployed service**: `failed()` in `app/api.py` at `ffc4c62` writes both in the same envelope as the `400`, `403` and `404` observed in this file, with no `Retry-After`. Its `request_id` is `uuid.uuid4().hex`, 32 lowercase hexadecimal digits new for each request, shown here as `…`. Both carry code `budget_exhausted`, so only `message` tells them apart.

The service's own daily cap, **from the code at the deployed commit, not from a call against the deployed service**:

```json
{"error":{"code":"budget_exhausted","message":"the service's daily spend cap is reached","request_id":"…"}}
```

The model provider's spend limit, **from the code at the deployed commit, not from a call against the deployed service**:

```json
{"error":{"code":"budget_exhausted","message":"the model provider's spend limit is reached","request_id":"…"}}
```

Human-verification challenge: none. The hostname resolves only to Fly.io's addresses. Every response came from `server: Fly/366e4bf88 (2026-10-27)` through `via: 2 fly.io, 2 fly.io`, with no header from any other proxy or challenge. Each scripted request below, with no cookie or token, was answered on its first try.

Uptime: on Fly's free trial the Machine stops 5 minutes after each start, and the next request starts it again. How long the trial lasts: UNKNOWN.

- One Fly Machine serves: `d8911400c4d6e8`, a `shared-cpu-1x` with 1 GB in `iad`. It is set to suspend when idle and to start on a request: `auto_stop_machines = "suspend"`, `auto_start_machines = true`, `min_machines_running = 0` (`flyctl config show`, `flyctl machine list`).
- The Fly account is on its free trial. Fly's GraphQL API gives the organisation `billingStatus` `TRIAL_ACTIVE`, `isCreditCardSaved` false and `creditBalance` 0.
- On the trial a Machine is stopped, not suspended, 5 minutes after it starts. This check's first request started it at 23:43:41.978Z, and Fly stopped it at 23:48:41.98Z (`flyctl machine status` events). Fly logged: `Trial machine stopping. To run for longer than 5m0s, add a credit card by visiting https://fly.io/trial.` (`flyctl logs`).
- A stopped Machine is started by the next request, which waits for it. Here `GET /v1/health` took 18.65 s end to end, with uvicorn listening about 15 s after the start (`flyctl logs`). The first chat after it took 16.0 s (`latency_ms` 15125), and the comparison after that 3.3 s. Release v7 was started the same way on 2026-11-12: `GET /v1/health` took 18.77 s, and the comparison under Contract, the first chat or comparison its process served, took 14.56 s (`latency_ms` 13815). Release v8, which computes BM25's corpus statistics as it starts rather than at its first search, was started the same way on 2026-11-18: `GET /v1/health` took 32.93 s, with uvicorn listening about 25 s after the Machine started, where v7's last two starts, on 2026-11-17 and 2026-11-18, listened about 16 and 14 s after theirs (`flyctl logs`). The first comparison its process served, of the same question, took 13.84 s (`latency_ms` 12315), and the one sent after it 4.13 s (`latency_ms` 2794). Two more starts of v8 that day, at 16:17 and 16:24 UTC, listened about 33 and 25 s after the Machine started, and their first comparisons took 7.74 and 7.68 s (`latency_ms` 5442 and 6748), the ones after them 3.85 and 6.27 s (`latency_ms` 3195 and 5322). Release v9, which also reads the dense search's index into the database's cache as it starts, was started the same way that day: `GET /v1/health` took 35.01 s, with uvicorn listening about 28 s after the Machine started (`flyctl logs`). The first comparison its process served took 5.52 s (`latency_ms` 4316), and the one sent after it 4.51 s (`latency_ms` 3859). Release v10, which reads BM25's corpus statistics where the index build stored them rather than computing them as it starts, was started the same way that day: `GET /v1/health` took 22.72 s, with uvicorn listening about 17 s after the Machine started (`flyctl logs`). The first comparison its process served took 5.45 s (`latency_ms` 4835), and the one sent after it 3.82 s (`latency_ms` 3048). Release v11, which reads the whole corpus into the database's cache as it starts, was measured from commit `c61310f` with that change not yet committed: started the same way that day, `GET /v1/health` took 22.47 s, with uvicorn listening about 19 s after the Machine started, and its first comparison took 5.29 s (`latency_ms` 3104) and the next 3.39 s (`latency_ms` 3071). Release v12, the same code built from its commit, `ffc4c62`, was started the same way that day: `GET /v1/health` took 23.70 s, with uvicorn listening about 19 s after the Machine started (`flyctl logs`).
- A quiet spell leaves the database's cache cold even when the Machine is not: Neon scales its compute to zero after 5 minutes without a query, and a suspended Machine resumes without starting again. From release v11, the first request through Fly's proxy after 5 minutes without the database, whatever its route, `GET /v1/health` and `GET /v1/meta` included, is answered at once and starts reading the corpus back into the cache beside it, so the request the site sends as a page opens starts it; Fly's own health checks start none. Measured on v11 on 2026-11-18, comparisons sent 20 s after such a request: a Machine it resumed from suspension answered it in 0.79 s and the comparisons in 4.18 and 3.92 s (`latency_ms` 3774 and 3431), where v10 after a resume had taken 7.25 and 4.78 s (`latency_ms` 6801 and 4401); a Machine already running when only the database had scaled to zero answered it in 0.45 s and the comparisons in 4.77 and 3.13 s (`latency_ms` 4426 and 2697). A comparison sent a few seconds after that request can still find the cache in part cold; how many seconds was not measured.
- How much of the trial's runtime is left: UNKNOWN. Fly's API above reports no such figure.
- What the URL answers once the trial ends or its runtime is spent: UNKNOWN. It was not observed.

## Contract

**openapi.json.** Three fields, each with its source:

- **Path:** `GET https://baseweight-service.fly.dev/openapi.json`, from a call. The same schema is also committed as `openapi.json` at the service repository's root.
- **Generation date:** 2026-11-12, between 00:56:41.545Z and 00:56:58Z.
  - The app generates the schema once per process, on first use, and keeps it (`contract()` in `app/api.py` at the deployed commit).
  - The process that served this copy started with the Machine at 00:56:41.545Z (`flyctl machine status` events), and served it at 00:56:58Z by the response's `date` header.
- **git_sha:** `ec474ed33f094d6f8ba5891673e3951333b4d211`, with no `-dirty` suffix, from a call.
  - It came from `GET /v1/health` to the same process, answered just before the schema was asked for, in the same second by both responses' `date` headers. The schema itself names no commit; its `info.version` is `"1"`.
  - It is the same process because the app has one Machine (`flyctl machine list`), which ran once around both requests, from 00:56:41.545Z to 01:01:42.217Z, when the trial stopped it.

The served copy is OpenAPI 3.1.0, 9,871 bytes, sha256 `1f5decd86da99f8b67102c5f69a2a25e3d0d0e042eea2590551175e3fecd53f9`. Parsed, it equals the committed file, which holds the same JSON indented. That file's sha256 is `67d4c2b3ef947739f7dcc97418b43cc73179eb77e8848f9cbd2801f28377bba3`, and it last changed in commit `ec474ed` at 00:55 UTC on 2026-11-12, which dates the committed copy, not the served one.

**Rungs.** Served by `/v1/compare`: `closed_book`, `bm25`, `hybrid` and `full`, in that order. The real comparison below answered with those four, each with `error: null`, and the deployed `openapi.json`'s `Rung.name` allows exactly those four.

Rungs that cannot be served at all because they need vectors of their own: **none**. Established three ways, each named by its source:

- **From calls.** The served rungs are the four in the deployed `Rung.name` enum. In the real comparison, `bm25`, `hybrid` and `full` each cited chunk `64579`, the chunk the chat cited from the index whose `index_version` `/v1/health` reports.
- **From the code at the deployed commit, not from a call** (`git show ffc4c62:` of `app/api.py`, `app/retrieval.py` and `ops/migrations/`):
  - `closed_book` retrieves nothing.
  - `bm25` searches `chunks.tsv`, through `lexical()`.
  - `hybrid` searches `chunks.embedding` and `chunks.tsv`, through `hybrid()`. `full` does the same, through `retrieve()`, which calls `hybrid()` and then reranks.
  - Every search connects through `db.connect`, to the one database `DATABASE_URL` names.
  - `chunks.embedding halfvec(1024)` is the only vector column the migrations create, so no served rung reads vectors of its own.
- **From the design, not a command.** The evaluation ladder's two other rungs, `dense` and `hybrid_rerank`, read that same index. They are not served: neither is in the enum.

**Stages.** Each rung's `stages` lists the served pipeline's eight stages in the order it runs them, `rewrite`, `embed`, `dense`, `bm25`, `fuse`, `rerank`, `generate` and `verify`, each with `runs`, whether that rung runs it, so a stage the rung skips is listed with `runs: false`, never left out. A page can draw each rung's setup from it, and keep showing `label` as the rung's own words.

- **From a call.** In the real comparison below, every rung listed all eight in that order. `closed_book` marked `generate` alone as run; `bm25` marked `bm25`, `generate` and `verify`; `hybrid` marked `embed`, `dense`, `bm25`, `fuse`, `generate` and `verify`; and `full` marked all eight.
- **From the code at the deployed commit and the design, not a call.** The list describes the rung, not one run of it: a failed rung lists the same stages as an answered one, its `error` saying the run stopped, and nothing says at which stage. A stage left nothing to work on still runs, as `rerank` and `verify` do after a search that found nothing. `generate` is the one stage every rung runs, listed so that no stage goes unstated.

**trace_id.** Trace links are not public, and the site must not offer them.

- The deployed commit's `ops/otel-collector.fly.yaml`, which the image's start script loads, exports traces to Langfuse Cloud at `https://us.cloud.langfuse.com/api/public/otel`.
- It keeps ordinary traces at `sampling_percentage: 50`, so a returned `trace_id` can name a trace that was not kept.
- Reading the chat's trace below without credentials got `401` from both `https://us.cloud.langfuse.com/api/public/traces/{id}` and `https://us.cloud.langfuse.com/api/public/v2/observations?traceId={id}`.
- No response carries a trace URL.

**Statuses.** As the deployed `openapi.json` gives them:

| Route | Status | Body | Description |
|---|---|---|---|
| `GET /v1/health` | 200 | `Health` | Successful Response |
| `GET /v1/health` | 500 | `Envelope` | internal: the service failed |
| `GET /v1/meta` | 200 | `Meta` | Successful Response |
| `GET /v1/meta` | 500 | `Envelope` | internal: the service failed |
| `POST /v1/chat` | 200 | `ChatResponse` | Successful Response |
| `POST /v1/chat` | 400 | `Envelope` | invalid_request: the body is not one the request schema allows |
| `POST /v1/chat` | 429 | `Envelope`, `Retry-After` header | rate_limited: this client's hourly limit is reached, or the model provider is rate limiting the service |
| `POST /v1/chat` | 500 | `Envelope` | internal: the service failed |
| `POST /v1/chat` | 502 | `Envelope` | upstream_error: the generator, the judge, the embedder, the reranker or their provider failed |
| `POST /v1/chat` | 503 | `Envelope` | budget_exhausted: the service's daily spend cap or the model provider's spend limit is reached, which is not an outage |
| `POST /v1/compare` | 200 | `CompareResponse` | Successful Response |
| `POST /v1/compare` | 400 | `Envelope` | invalid_request: the body is not one the request schema allows |
| `POST /v1/compare` | 429 | `Envelope`, `Retry-After` header | rate_limited: this client's hourly limit is reached, or the model provider is rate limiting the service |
| `POST /v1/compare` | 500 | `Envelope` | internal: the service failed |
| `POST /v1/compare` | 503 | `Envelope` | budget_exhausted: the service's daily spend cap or the model provider's spend limit is reached, which is not an outage |

Two more statuses were answered here with the same `Envelope`, though `openapi.json` does not list them: `403` for an `Origin` not listed, and `404` for an unknown path. Both are shown above.

**Fields.** Every field of every response, flattened from the deployed `openapi.json` by script. *Required* means the key is always present, its value possibly `null` where the type allows it. `charged_usd` is the only key a response may leave out. Inside `rungs[].error`, the three fields are present whenever `error` is an object.

`Health`

| Field | Type | Required | Constraint |
|---|---|---|---|
| `status` | string | yes | always `"ok"` |
| `git_sha` | string | yes |  |
| `index_version` | string | yes |  |
| `generator_model` | string | yes |  |
| `embedding_model` | string | yes |  |
| `reranker_model` | string | yes |  |
| `corpus` | string | yes |  |
| `doc_count` | integer | yes |  |
| `chunk_count` | integer | yes |  |

`Meta`

| Field | Type | Required | Constraint |
|---|---|---|---|
| `models` | object (Models) | yes |  |
| `models.generator` | object (Model) | yes |  |
| `models.generator.id` | string | yes |  |
| `models.generator.license` | string or null | yes |  |
| `models.judge` | object (Model) | yes |  |
| `models.judge.id` | string | yes |  |
| `models.judge.license` | string or null | yes |  |
| `models.embedding` | object (Model) | yes |  |
| `models.embedding.id` | string | yes |  |
| `models.embedding.license` | string or null | yes |  |
| `models.reranker` | object (Model) | yes |  |
| `models.reranker.id` | string | yes |  |
| `models.reranker.license` | string or null | yes |  |
| `corpus` | string | yes |  |
| `attribution` | string | yes |  |
| `pipeline` | string | yes | always `"full"` |
| `limits` | object (Limits) | yes |  |
| `limits.max_turns_per_hour` | integer or null | yes |  |
| `limits.max_output_tokens` | integer | yes |  |
| `limits.max_steps` | integer | yes |  |
| `public_mode` | string | yes | always `"read_only"` |

`ChatResponse`

| Field | Type | Required | Constraint |
|---|---|---|---|
| `answer` | string | yes |  |
| `citations` | array of object (Citation) | yes |  |
| `citations[].marker` | string | yes |  |
| `citations[].chunk_id` | string | yes |  |
| `citations[].source_doc_id` | string | yes |  |
| `citations[].page_title` | string | yes |  |
| `citations[].url` | string | yes |  |
| `citations[].snippet` | string | yes |  |
| `citations[].score` | number | yes |  |
| `citations[].supported` | boolean | yes |  |
| `citation_supported_ratio` | number or null | yes |  |
| `trace_id` | string or null | yes |  |
| `model` | string or null | yes |  |
| `index_version` | string | yes |  |
| `usage` | object (Usage) | yes |  |
| `usage.input_tokens` | integer or null | yes |  |
| `usage.output_tokens` | integer or null | yes |  |
| `usage.cost_usd` | number or null | yes |  |
| `latency_ms` | integer | yes |  |
| `charged_usd` | number or null | no |  |

`CompareResponse`

| Field | Type | Required | Constraint |
|---|---|---|---|
| `rungs` | array of object (Rung) | yes |  |
| `rungs[].name` | string | yes | one of `closed_book`, `bm25`, `hybrid`, `full` |
| `rungs[].label` | string | yes |  |
| `rungs[].answer` | string or null | yes |  |
| `rungs[].citations` | array of object (Citation) | yes |  |
| `rungs[].citations[].marker` | string | yes |  |
| `rungs[].citations[].chunk_id` | string | yes |  |
| `rungs[].citations[].source_doc_id` | string | yes |  |
| `rungs[].citations[].page_title` | string | yes |  |
| `rungs[].citations[].url` | string | yes |  |
| `rungs[].citations[].snippet` | string | yes |  |
| `rungs[].citations[].score` | number | yes |  |
| `rungs[].citations[].supported` | boolean | yes |  |
| `rungs[].passage_titles` | array of string | yes |  |
| `rungs[].stages` | array of object (Stage) | yes |  |
| `rungs[].stages[].name` | string | yes | one of `rewrite`, `embed`, `dense`, `bm25`, `fuse`, `rerank`, `generate`, `verify` |
| `rungs[].stages[].runs` | boolean | yes |  |
| `rungs[].latency_ms` | integer | yes |  |
| `rungs[].usage` | object (Usage) | yes |  |
| `rungs[].usage.input_tokens` | integer or null | yes |  |
| `rungs[].usage.output_tokens` | integer or null | yes |  |
| `rungs[].usage.cost_usd` | number or null | yes |  |
| `rungs[].error` | object (Error) or null | yes |  |
| `rungs[].error.code` | string | yes | one of `rate_limited`, `budget_exhausted`, `invalid_request`, `upstream_error`, `internal` |
| `rungs[].error.message` | string | yes |  |
| `rungs[].error.request_id` | string | yes |  |
| `rungs[].charged_usd` | number or null | no |  |
| `trace_id` | string or null | yes |  |
| `latency_ms` | integer | yes |  |

`Envelope`

| Field | Type | Required | Constraint |
|---|---|---|---|
| `error` | object (Error) | yes |  |
| `error.code` | string | yes | one of `rate_limited`, `budget_exhausted`, `invalid_request`, `upstream_error`, `internal` |
| `error.message` | string | yes |  |
| `error.request_id` | string | yes |  |

A citation's `score` has a different scale on each rung, as the responses below show though the schema does not. The same chunk, `64579`, scored `61.051183656459415` on `bm25`, `0.03278688524590164` on `hybrid` and `0.998902440071106` on `full` in the comparison of 2026-11-12, and `0.9989712238311768` in the chat of 2026-10-28.

The requests, from the same file. Both refuse any key they do not list (`additionalProperties: false`).

`ChatRequest`

| Field | Type | Required | Constraint |
|---|---|---|---|
| `query` | string | yes | min length `1`; max length `2000`; pattern `^[^\x00]*$` |
| `session_id` | string or null | no | max length `128` |
| `top_k` | integer or null | no | min `1`; max `8` |

`CompareRequest`

| Field | Type | Required | Constraint |
|---|---|---|---|
| `query` | string | yes | min length `1`; max length `2000`; pattern `^[^\x00]*$` |
| `session_id` | string or null | no | max length `128` |

A request outside them is answered `400`. `{"query": ""}` sent to `/v1/chat` got `{"error":{"code":"invalid_request","message":"query: String should have at least 1 character","request_id":"c114e377e87d449d8132adf74cb40a14"}}`.

**Real requests and responses.** Sent with curl 7.81.0 over HTTP/2 from the development machine, with `Origin: https://www.baseweight.co` on all but `/openapi.json`. Each request is shown as curl reported sending it, and each response's headers and body as received.

### `GET /v1/health`

Sent at 2026-10-28T23:43:41.129Z, answered in 18.65 s.

```http
GET /v1/health HTTP/2
Host: baseweight-service.fly.dev
user-agent: curl/7.81.0
accept: */*
origin: https://www.baseweight.co
```

```http
HTTP/2 200 
date: Wed, 28 Oct 2026 23:43:58 GMT
server: Fly/366e4bf88 (2026-10-27)
content-length: 344
content-type: application/json
access-control-expose-headers: Retry-After
access-control-allow-origin: https://www.baseweight.co
vary: Origin
via: 2 fly.io, 2 fly.io
fly-request-id: 01M62EBS0D4NGTZB34QW86APG8-sjc

{"status":"ok","git_sha":"5eedbfd95342d767daf06977a8c8e8cba012cd67","index_version":"bc85b0eaf3fa0646bf3d4c94f86b48d72cc2a3ef4d3f9fb4aa6ab04b6b8f5d3f","generator_model":"openai/gpt-oss-120b","embedding_model":"Qwen/Qwen3-Embedding-0.6B","reranker_model":"Qwen/Qwen3-Reranker-0.6B","corpus":"kilt-wikipedia","doc_count":5787,"chunk_count":29907}
```

### `GET /v1/meta`

Sent at 2026-11-01T20:34:16.463Z to release v6, answered in 0.44 s.

```http
GET /v1/meta HTTP/2
Host: baseweight-service.fly.dev
user-agent: curl/7.81.0
accept: */*
origin: https://www.baseweight.co
```

```http
HTTP/2 200 
date: Sun, 01 Nov 2026 20:34:16 GMT
server: Fly/366e4bf88 (2026-10-27)
content-length: 542
content-type: application/json
access-control-expose-headers: Retry-After
access-control-allow-origin: https://www.baseweight.co
vary: Origin
via: 2 fly.io, 2 fly.io
fly-request-id: 01M6CD3TV9NPCX085HQCMPHNYT-sjc

{"models":{"generator":{"id":"openai/gpt-oss-120b","license":"Apache-2.0"},"judge":{"id":"qwen/qwen3.8-27b","license":"Apache-2.0"},"embedding":{"id":"Qwen/Qwen3-Embedding-0.6B","license":"Apache-2.0"},"reranker":{"id":"Qwen/Qwen3-Reranker-0.6B","license":"Apache-2.0"}},"corpus":"kilt-wikipedia","attribution":"Modified passages from Wikipedia articles, under CC BY-SA 3.0: https://creativecommons.org/licenses/by-sa/3.0/","pipeline":"full","limits":{"max_turns_per_hour":20,"max_output_tokens":4096,"max_steps":1},"public_mode":"read_only"}
```

### `GET /openapi.json`

Sent at 2026-11-12T00:56:59.014Z to release v7, answered in 0.50 s.

```http
GET /openapi.json HTTP/2
Host: baseweight-service.fly.dev
user-agent: curl/7.81.0
accept: */*
```

```http
HTTP/2 200 
date: Thu, 12 Nov 2026 00:56:58 GMT
server: Fly/366e4bf88 (2026-10-27)
content-length: 9871
content-type: application/json
vary: Origin
via: 2 fly.io, 2 fly.io
fly-request-id: 01M76M4248D85X1CEQYSR392YM-lax

{"openapi":"3.1.0","info":{"title":"service","version":"1"},"paths":{"/v1/health":{"get":{"summary":"Health","operationId":"health_v1_health_get","responses":{"200":{"description":"Successful Response","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Health"}}}},"500":{"description":"internal: the service failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}}}}},"/v1/meta":{"get":{"summary":"Meta","operationId":"meta_v1_meta_get","responses":{"200":{"description":"Successful Response","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Meta"}}}},"500":{"description":"internal: the service failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}}}}},"/v1/chat":{"post":{"summary":"Chat","operationId":"chat_v1_chat_post","requestBody":{"content":{"application/json":{"schema":{"$ref":"#/components/schemas/ChatRequest"}}},"required":true},"responses":{"200":{"description":"Successful Response","content":{"application/json":{"schema":{"$ref":"#/components/schemas/ChatResponse"}}}},"400":{"description":"invalid_request: the body is not one the request schema allows","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"429":{"description":"rate_limited: this client's hourly limit is reached, or the model provider is rate limiting the service","headers":{"Retry-After":{"description":"Seconds to wait: always for this client's own limit, for the provider's when it gave them","schema":{"type":"integer"}}},"content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"500":{"description":"internal: the service failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"502":{"description":"upstream_error: the generator, the judge, the embedder, the reranker or their provider failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"503":{"description":"budget_exhausted: the service's daily spend cap or the model provider's spend limit is reached, which is not an outage","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}}}}},"/v1/compare":{"post":{"summary":"Compare","operationId":"compare_v1_compare_post","requestBody":{"content":{"application/json":{"schema":{"$ref":"#/components/schemas/CompareRequest"}}},"required":true},"responses":{"200":{"description":"Successful Response","content":{"application/json":{"schema":{"$ref":"#/components/schemas/CompareResponse"}}}},"400":{"description":"invalid_request: the body is not one the request schema allows","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"429":{"description":"rate_limited: this client's hourly limit is reached, or the model provider is rate limiting the service","headers":{"Retry-After":{"description":"Seconds to wait: always for this client's own limit, for the provider's when it gave them","schema":{"type":"integer"}}},"content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"500":{"description":"internal: the service failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"503":{"description":"budget_exhausted: the service's daily spend cap or the model provider's spend limit is reached, which is not an outage","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}}}}}},"components":{"schemas":{"ChatRequest":{"properties":{"query":{"type":"string","maxLength":2000,"minLength":1,"pattern":"^[^\\x00]*$","title":"Query"},"session_id":{"anyOf":[{"type":"string","maxLength":128},{"type":"null"}],"title":"Session Id"},"top_k":{"anyOf":[{"type":"integer","maximum":8.0,"minimum":1.0},{"type":"null"}],"title":"Top K"}},"additionalProperties":false,"type":"object","required":["query"],"title":"ChatRequest"},"ChatResponse":{"properties":{"answer":{"type":"string","title":"Answer"},"citations":{"items":{"$ref":"#/components/schemas/Citation"},"type":"array","title":"Citations"},"citation_supported_ratio":{"anyOf":[{"type":"number"},{"type":"null"}],"title":"Citation Supported Ratio"},"trace_id":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"Trace Id"},"model":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"Model"},"index_version":{"type":"string","title":"Index Version"},"usage":{"$ref":"#/components/schemas/Usage"},"latency_ms":{"type":"integer","title":"Latency Ms"},"charged_usd":{"anyOf":[{"type":"number"},{"type":"null"}],"title":"Charged Usd"}},"type":"object","required":["answer","citations","citation_supported_ratio","trace_id","model","index_version","usage","latency_ms"],"title":"ChatResponse"},"Citation":{"properties":{"marker":{"type":"string","title":"Marker"},"chunk_id":{"type":"string","title":"Chunk Id"},"source_doc_id":{"type":"string","title":"Source Doc Id"},"page_title":{"type":"string","title":"Page Title"},"url":{"type":"string","title":"Url"},"snippet":{"type":"string","title":"Snippet"},"score":{"type":"number","title":"Score"},"supported":{"type":"boolean","title":"Supported"}},"type":"object","required":["marker","chunk_id","source_doc_id","page_title","url","snippet","score","supported"],"title":"Citation"},"CompareRequest":{"properties":{"query":{"type":"string","maxLength":2000,"minLength":1,"pattern":"^[^\\x00]*$","title":"Query"},"session_id":{"anyOf":[{"type":"string","maxLength":128},{"type":"null"}],"title":"Session Id"}},"additionalProperties":false,"type":"object","required":["query"],"title":"CompareRequest"},"CompareResponse":{"properties":{"rungs":{"items":{"$ref":"#/components/schemas/Rung"},"type":"array","title":"Rungs"},"trace_id":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"Trace Id"},"latency_ms":{"type":"integer","title":"Latency Ms"}},"type":"object","required":["rungs","trace_id","latency_ms"],"title":"CompareResponse"},"Envelope":{"properties":{"error":{"$ref":"#/components/schemas/Error"}},"type":"object","required":["error"],"title":"Envelope"},"Error":{"properties":{"code":{"type":"string","enum":["rate_limited","budget_exhausted","invalid_request","upstream_error","internal"],"title":"Code"},"message":{"type":"string","title":"Message"},"request_id":{"type":"string","title":"Request Id"}},"type":"object","required":["code","message","request_id"],"title":"Error"},"Health":{"properties":{"status":{"type":"string","const":"ok","title":"Status"},"git_sha":{"type":"string","title":"Git Sha"},"index_version":{"type":"string","title":"Index Version"},"generator_model":{"type":"string","title":"Generator Model"},"embedding_model":{"type":"string","title":"Embedding Model"},"reranker_model":{"type":"string","title":"Reranker Model"},"corpus":{"type":"string","title":"Corpus"},"doc_count":{"type":"integer","title":"Doc Count"},"chunk_count":{"type":"integer","title":"Chunk Count"}},"type":"object","required":["status","git_sha","index_version","generator_model","embedding_model","reranker_model","corpus","doc_count","chunk_count"],"title":"Health"},"Limits":{"properties":{"max_turns_per_hour":{"anyOf":[{"type":"integer"},{"type":"null"}],"title":"Max Turns Per Hour"},"max_output_tokens":{"type":"integer","title":"Max Output Tokens"},"max_steps":{"type":"integer","title":"Max Steps"}},"type":"object","required":["max_turns_per_hour","max_output_tokens","max_steps"],"title":"Limits"},"Meta":{"properties":{"models":{"$ref":"#/components/schemas/Models"},"corpus":{"type":"string","title":"Corpus"},"attribution":{"type":"string","title":"Attribution"},"pipeline":{"type":"string","const":"full","title":"Pipeline"},"limits":{"$ref":"#/components/schemas/Limits"},"public_mode":{"type":"string","const":"read_only","title":"Public Mode"}},"type":"object","required":["models","corpus","attribution","pipeline","limits","public_mode"],"title":"Meta"},"Model":{"properties":{"id":{"type":"string","title":"Id"},"license":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"License"}},"type":"object","required":["id","license"],"title":"Model"},"Models":{"properties":{"generator":{"$ref":"#/components/schemas/Model"},"judge":{"$ref":"#/components/schemas/Model"},"embedding":{"$ref":"#/components/schemas/Model"},"reranker":{"$ref":"#/components/schemas/Model"}},"type":"object","required":["generator","judge","embedding","reranker"],"title":"Models"},"Rung":{"properties":{"name":{"type":"string","enum":["closed_book","bm25","hybrid","full"],"title":"Name"},"label":{"type":"string","title":"Label"},"answer":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"Answer"},"citations":{"items":{"$ref":"#/components/schemas/Citation"},"type":"array","title":"Citations"},"passage_titles":{"items":{"type":"string"},"type":"array","title":"Passage Titles"},"stages":{"items":{"$ref":"#/components/schemas/Stage"},"type":"array","title":"Stages"},"latency_ms":{"type":"integer","title":"Latency Ms"},"usage":{"$ref":"#/components/schemas/Usage"},"error":{"anyOf":[{"$ref":"#/components/schemas/Error"},{"type":"null"}]},"charged_usd":{"anyOf":[{"type":"number"},{"type":"null"}],"title":"Charged Usd"}},"type":"object","required":["name","label","answer","citations","passage_titles","stages","latency_ms","usage","error"],"title":"Rung"},"Stage":{"properties":{"name":{"type":"string","enum":["rewrite","embed","dense","bm25","fuse","rerank","generate","verify"],"title":"Name"},"runs":{"type":"boolean","title":"Runs"}},"type":"object","required":["name","runs"],"title":"Stage"},"Usage":{"properties":{"input_tokens":{"anyOf":[{"type":"integer"},{"type":"null"}],"title":"Input Tokens"},"output_tokens":{"anyOf":[{"type":"integer"},{"type":"null"}],"title":"Output Tokens"},"cost_usd":{"anyOf":[{"type":"number"},{"type":"null"}],"title":"Cost Usd"}},"type":"object","required":["input_tokens","output_tokens","cost_usd"],"title":"Usage"}}}}
```

### `POST /v1/chat`

Sent at 2026-10-28T23:44:03.159Z, answered in 16.01 s.

```http
POST /v1/chat HTTP/2
Host: baseweight-service.fly.dev
user-agent: curl/7.81.0
accept: */*
origin: https://www.baseweight.co
content-type: application/json
content-length: 111

{"query": "Which piece did Ludwig van Beethoven publish in 1801 that was dedicated to Count Moritz von Fries?"}
```

```http
HTTP/2 200 
date: Wed, 28 Oct 2026 23:44:02 GMT
server: Fly/366e4bf88 (2026-10-27)
content-length: 1607
content-type: application/json
access-control-expose-headers: Retry-After
access-control-allow-origin: https://www.baseweight.co
vary: Origin
via: 2 fly.io, 2 fly.io
fly-request-id: 01M62ECETHP8AVKW4HRWXM0637-sjc

{"answer":"Beethoven's Violin Sonata No. 5 in F major, Opus 24, published in 1801, was dedicated to Count Moritz von Fries.[c1]","citations":[{"marker":"c1","chunk_id":"64579","source_doc_id":"3441","page_title":"Violin Sonata No. 5 (Beethoven)","url":"https://en.wikipedia.org/wiki/Violin_Sonata_No._5_(Beethoven)","snippet":"Violin Sonata No. 5 (Beethoven)\nThe Violin Sonata No. 5 in F major, Opus 24, is a violin sonata by Ludwig van Beethoven. It is often known as the \"Spring Sonata\" (\"Frühlingssonate\"), and was published in 1801. It was dedicated to Count Moritz von Fries, a patron to whom Beethoven also dedicated two other works of the same year—the C major string quintet and the fourth violin sonata—as well as his later seventh symphony.\nThe work is in four movements:\n1. \"Allegro\"\n2. \"Adagio molto espressivo\"\n3. \"Scherzo: Allegro molto\"\n4. \"Rondo: Allegro ma non troppo\"\nThe \"Scherzo\" and its trio are particularly brief. The entire sonata takes approximately 22 minutes to perform. The name \"Spring Sonata\" was given to it after Beethoven's death.\nThe \"Allegro\" movement is featured in the stage show \"Fame\" and in the syllabus of grade 8 of ABRSM's bowed strings exam from 2016 till 2019.","score":0.9989712238311768,"supported":true}],"citation_supported_ratio":1.0,"trace_id":"2a0dcfc288bb4a3b1e1a0319de344875","model":"openai/gpt-oss-120b","index_version":"bc85b0eaf3fa0646bf3d4c94f86b48d72cc2a3ef4d3f9fb4aa6ab04b6b8f5d3f","usage":{"input_tokens":3392,"output_tokens":472,"cost_usd":0.0013856800000000002},"latency_ms":15125,"charged_usd":0.00138568}
```

### `POST /v1/compare`

Sent at 2026-11-12T00:56:59.537Z to release v7, answered in 14.56 s. It was the first chat or comparison the process served.

```http
POST /v1/compare HTTP/2
Host: baseweight-service.fly.dev
user-agent: curl/7.81.0
accept: */*
origin: https://www.baseweight.co
content-type: application/json
content-length: 111

{"query": "Which piece did Ludwig van Beethoven publish in 1801 that was dedicated to Count Moritz von Fries?"}
```

```http
HTTP/2 200 
date: Thu, 12 Nov 2026 00:56:59 GMT
server: Fly/366e4bf88 (2026-10-27)
content-length: 6846
content-type: application/json
access-control-expose-headers: Retry-After
access-control-allow-origin: https://www.baseweight.co
vary: Origin
via: 2 fly.io, 2 fly.io
fly-request-id: 01M76M42MW5Y9Q6CGSAFFHPNJ6-lax

{"rungs":[{"name":"closed_book","label":"No search: the model answers from what it learned in training, and cites nothing.","answer":"Beethoven's Piano Concerto No. 2 in B‑flat major, Op. 19, which was published in 1801 and dedicated to Count Moritz von Fries.","citations":[],"passage_titles":[],"stages":[{"name":"rewrite","runs":false},{"name":"embed","runs":false},{"name":"dense","runs":false},{"name":"bm25","runs":false},{"name":"fuse","runs":false},{"name":"rerank","runs":false},{"name":"generate","runs":true},{"name":"verify","runs":false}],"latency_ms":1323,"usage":{"input_tokens":565,"output_tokens":530,"cost_usd":0.00040275},"error":null,"charged_usd":0.00040275},{"name":"bm25","label":"Keyword search: the passages sharing most of the question's words, ranked by BM25.","answer":"Beethoven published the Violin Sonata No. 5 in F major, Op. 24, in 1801 and dedicated it to Count Moritz von Fries.[c1]","citations":[{"marker":"c1","chunk_id":"64579","source_doc_id":"3441","page_title":"Violin Sonata No. 5 (Beethoven)","url":"https://en.wikipedia.org/wiki/Violin_Sonata_No._5_(Beethoven)","snippet":"Violin Sonata No. 5 (Beethoven)\nThe Violin Sonata No. 5 in F major, Opus 24, is a violin sonata by Ludwig van Beethoven. It is often known as the \"Spring Sonata\" (\"Frühlingssonate\"), and was published in 1801. It was dedicated to Count Moritz von Fries, a patron to whom Beethoven also dedicated two other works of the same year—the C major string quintet and the fourth violin sonata—as well as his later seventh symphony.\nThe work is in four movements:\n1. \"Allegro\"\n2. \"Adagio molto espressivo\"\n3. \"Scherzo: Allegro molto\"\n4. \"Rondo: Allegro ma non troppo\"\nThe \"Scherzo\" and its trio are particularly brief. The entire sonata takes approximately 22 minutes to perform. The name \"Spring Sonata\" was given to it after Beethoven's death.\nThe \"Allegro\" movement is featured in the stage show \"Fame\" and in the syllabus of grade 8 of ABRSM's bowed strings exam from 2016 till 2019.","score":61.051183656459415,"supported":true}],"passage_titles":["Violin Sonata No. 5 (Beethoven)","Symphony No. 7 (Beethoven)","Macroeconomics","524 Fidelio","Grace Jane Wallace","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Hermann Göring"],"stages":[{"name":"rewrite","runs":false},{"name":"embed","runs":false},{"name":"dense","runs":false},{"name":"bm25","runs":true},{"name":"fuse","runs":false},{"name":"rerank","runs":false},{"name":"generate","runs":true},{"name":"verify","runs":true}],"latency_ms":11212,"usage":{"input_tokens":3013,"output_tokens":506,"cost_usd":0.0011705},"error":null,"charged_usd":0.0011705},{"name":"hybrid","label":"Keyword and meaning search: BM25 and embedding similarity fused, with no rewrite or rerank.","answer":"Beethoven published the Violin Sonata No. 5 in F major, Opus 24, in 1801, and it was dedicated to Count Moritz von Fries.[c1]","citations":[{"marker":"c1","chunk_id":"64579","source_doc_id":"3441","page_title":"Violin Sonata No. 5 (Beethoven)","url":"https://en.wikipedia.org/wiki/Violin_Sonata_No._5_(Beethoven)","snippet":"Violin Sonata No. 5 (Beethoven)\nThe Violin Sonata No. 5 in F major, Opus 24, is a violin sonata by Ludwig van Beethoven. It is often known as the \"Spring Sonata\" (\"Frühlingssonate\"), and was published in 1801. It was dedicated to Count Moritz von Fries, a patron to whom Beethoven also dedicated two other works of the same year—the C major string quintet and the fourth violin sonata—as well as his later seventh symphony.\nThe work is in four movements:\n1. \"Allegro\"\n2. \"Adagio molto espressivo\"\n3. \"Scherzo: Allegro molto\"\n4. \"Rondo: Allegro ma non troppo\"\nThe \"Scherzo\" and its trio are particularly brief. The entire sonata takes approximately 22 minutes to perform. The name \"Spring Sonata\" was given to it after Beethoven's death.\nThe \"Allegro\" movement is featured in the stage show \"Fame\" and in the syllabus of grade 8 of ABRSM's bowed strings exam from 2016 till 2019.","score":0.03278688524590164,"supported":true}],"passage_titles":["Violin Sonata No. 5 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","524 Fidelio","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)"],"stages":[{"name":"rewrite","runs":false},{"name":"embed","runs":true},{"name":"dense","runs":true},{"name":"bm25","runs":true},{"name":"fuse","runs":true},{"name":"rerank","runs":false},{"name":"generate","runs":true},{"name":"verify","runs":true}],"latency_ms":12071,"usage":{"input_tokens":3035,"output_tokens":371,"cost_usd":0.0010958499999999998},"error":null,"charged_usd":0.00109585},{"name":"full","label":"The served pipeline: the question split into searches, keyword and meaning search fused, then reranked.","answer":"Beethoven's Violin Sonata No. 5 in F major, Op. 24, published in 1801, was dedicated to Count Moritz von Fries.[c1]","citations":[{"marker":"c1","chunk_id":"64579","source_doc_id":"3441","page_title":"Violin Sonata No. 5 (Beethoven)","url":"https://en.wikipedia.org/wiki/Violin_Sonata_No._5_(Beethoven)","snippet":"Violin Sonata No. 5 (Beethoven)\nThe Violin Sonata No. 5 in F major, Opus 24, is a violin sonata by Ludwig van Beethoven. It is often known as the \"Spring Sonata\" (\"Frühlingssonate\"), and was published in 1801. It was dedicated to Count Moritz von Fries, a patron to whom Beethoven also dedicated two other works of the same year—the C major string quintet and the fourth violin sonata—as well as his later seventh symphony.\nThe work is in four movements:\n1. \"Allegro\"\n2. \"Adagio molto espressivo\"\n3. \"Scherzo: Allegro molto\"\n4. \"Rondo: Allegro ma non troppo\"\nThe \"Scherzo\" and its trio are particularly brief. The entire sonata takes approximately 22 minutes to perform. The name \"Spring Sonata\" was given to it after Beethoven's death.\nThe \"Allegro\" movement is featured in the stage show \"Fame\" and in the syllabus of grade 8 of ABRSM's bowed strings exam from 2016 till 2019.","score":0.998902440071106,"supported":true}],"passage_titles":["Violin Sonata No. 5 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)"],"stages":[{"name":"rewrite","runs":true},{"name":"embed","runs":true},{"name":"dense","runs":true},{"name":"bm25","runs":true},{"name":"fuse","runs":true},{"name":"rerank","runs":true},{"name":"generate","runs":true},{"name":"verify","runs":true}],"latency_ms":13809,"usage":{"input_tokens":3390,"output_tokens":879,"cost_usd":0.0015514799999999998},"error":null,"charged_usd":0.00155148}],"trace_id":"f4c54f07f47a6fbe05246b8e22ff1b9b","latency_ms":13815}
```

**Deployed counts.** `chunk_count` `29907` and `index_version` `bc85b0eaf3fa0646bf3d4c94f86b48d72cc2a3ef4d3f9fb4aa6ab04b6b8f5d3f`, with `doc_count` `5787`, from `/v1/health` above. The chat's `index_version` is the same.

## Attribution

The required CC BY-SA attribution string for the site footer, exactly as the deployed service returned it:

```text
Modified passages from Wikipedia articles, under CC BY-SA 3.0: https://creativecommons.org/licenses/by-sa/3.0/
```

- **Command:** `curl -sS -v --max-time 150 -D meta.headers -o meta.body -w '%{http_code} %{time_total} %{remote_ip} %{http_version}\n' -H 'Origin: https://www.baseweight.co' https://baseweight-service.fly.dev/v1/meta`. It was sent at 2026-11-01T20:34:16.463Z to release v6, deployed from `3acf6d5`, and answered `200` in 0.44 s. The saved files' paths are shortened here.
- The string is that response's `attribution` field, copied out of the saved body by script rather than retyped. The whole response is pasted under `GET /v1/meta` in Contract.
- The passages' authors are credited only by each citation's link, the credit Wikipedia's terms of use let them be given, which the string no longer describes. Wherever the site shows a passage, it shows that citation's `page_title` and links its `url`, the article whose history lists them (ADR 0066).

## Results

ABSENT. No measured evaluation run has finished, so no `results/latest.json` exists to read.

- The service repository has no `results/` directory, and no commit on any branch has touched one (`git log --all -- results/`).
- No code in the repository writes `latest.json`, and the Makefile has no evaluation target.
- `evals/` holds only the committed question set.

## Known gaps

- No `503` was drawn. The two bodies under Daily cap are **from the code at the deployed commit, not from a call against the deployed service**.
- No `429` was drawn in the check of 2026-10-28. On record are ADR 0064's, from `/v1/chat`, and 2026-11-01's, from `/v1/compare`, under Retry window.
- The daily cap of $0.15 is **from the code at the deployed commit, not from a call against the deployed service**: no endpoint reports it, and no request here reached it.
- No `500`, `502` or `413` was drawn, and no rung failed, so a failed rung's `error` object, its `null` `answer` and its `stages` were not seen.
- The deployed code keeps the daily cap's and the hourly limits' counts in the process's memory, so each start begins them at zero. On the trial that happens on the first request after each 5-minute run. Not exercised here.
- The trial suspends no Machine itself, so suspend and resume were exercised on 2026-11-18 with `flyctl machine suspend`: a resume by a request took 0.79 s end to end, one by `flyctl machine start` took 284 ms by Fly's log, and the trial stopped a resumed Machine 5 minutes after the resume, not after its start (`flyctl machine status` events). Every arrival after the trial's own stop still pays a cold start like the one above.
- By the deployed code, a start that the service's own startup checks refuse exits before the service listens, so no request is served until the cause is fixed and the service redeployed. Not exercised.
- Whether the chat's and the comparison's traces survived the deployment's 50% sampling was not checked.
- The latencies above are single requests, not a distribution.
