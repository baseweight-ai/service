# Handoff to the site

What the deployed service is and how it answers, read on 2026-11-30 between 00:05 and 00:08 UTC, the times its responses' `date` headers give, from the release deployed on 2026-11-29 from commit `53cdcc0` with no uncommitted change, whose health reported `git_sha` `53cdcc090c82a31ef727aa55906601c18df970ed`. Since that day the service runs on one AWS Lightsail instance in `us-east-2`, behind Caddy, in place of Fly.io (ADR 0072). Each value names the command it came from, or the record it cites; a value read on an earlier date names that date. UNKNOWN means a value was not established, and says why. The daily cap and the 503 bodies are taken from the code at the deployed commit, `53cdcc0`, not from a call against the deployed service, and carry that flag in bold wherever they appear; other statements read from that code say so in their text. Where a statement rests on the design rather than on a command, it says so.

## Endpoint

`https://api.baseweight.co` · Auth: none · Allowed origins: `https://www.baseweight.co`, `http://127.0.0.1:8080`

- **BASE_URL.** The hostname `ops/Caddyfile` serves, and the host every request below went to. It resolves to `16.59.92.89` alone, with no AAAA record (`dig`), an address registered to Amazon.com, Inc. (RDAP): the static IP of the Lightsail instance that runs the service.
- **Auth: none.** Every request below carried no credential and was answered. The service's own credentials are on the server, in `/etc/baseweight/service.env`, readable by root alone, which `ops/push_secrets.sh` writes; the running container's environment names `DATABASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_ENDPOINT`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LLM_API_KEY`, `LLM_BASE_URL`, `RERANKER_API_KEY` and `RERANKER_BASE_URL` (`docker exec`, names only). The model providers' keys, the LLM key among them, are server-to-server only. The site sends no key and no auth header.

Allowed origins, as deployed: `https://www.baseweight.co` and `http://127.0.0.1:8080`, and no other. `docker exec baseweight-service printenv CORS_ORIGINS` gives the running container's entry, verbatim:

```text
https://www.baseweight.co,http://127.0.0.1:8080
```

- `https://www.baseweight.co` is the site. `http://127.0.0.1:8080` is a developer's copy of it, served on that machine as `python3 -m http.server 8080` serves it and opened at that address. `http://localhost:8080` is a different origin and is not listed, though the same server answers both, so a page opened at `localhost` is refused.
- Preflights for `POST /v1/chat` and `POST /v1/compare`, sent with curl: from each listed origin, `200` with `access-control-allow-origin` naming that origin, `access-control-allow-methods: GET, POST`, `access-control-allow-headers: Accept, Accept-Language, Content-Language, Content-Type` and `access-control-max-age: 600`; from `http://localhost:8080` and from `https://baseweight.co`, `403`.
- A request with no `Origin` header, as a server sends, was served: `GET /openapi.json` below.
- Adding an origin is a redeploy. The list is `CORS_ORIGINS` in `ops/deploy.sh`, comma-separated, and the service reads it once, as it starts (`configured()` in `app/api.py` at the deployed commit). A new origin is a new entry there and a run of `ops/deploy.sh`, with no change to code.
- The start is refused, and the service does not come up, if the list is empty, holds `*`, or holds an entry not written as a browser sends it: `scheme://host` in lowercase, with no path and no default port (`Settings` in the same file). It also refuses a plain `http` entry unless its host is a loopback address written as an IP, so `http://localhost:8080` cannot be listed.
- Preview deployments are not listed, and the list cannot cover them: each has a host generated per deployment, of the form `baseweight-<9 characters>-philipstevens4-4906s-projects.vercel.app`, the list matches whole origins with no wildcard, and the one tried on 2026-11-01, the latest then, answered `302` to Vercel's login. `https://baseweight.vercel.app`, which serves production with no login, is not listed either (ADR 0065).
- The apex, `https://baseweight.co`, is not listed and needs no entry: it answered `307` to the same path on `https://www.baseweight.co` for `/`, `/retrieval-service` and an unknown path, before any page loads, so a visitor who types it calls the service from www. Its preflights were refused `403`. The one for `POST /v1/chat` was answered at 00:05:12 UTC by its `date` header, in 0.35 s:

```http
OPTIONS /v1/chat HTTP/2
Host: api.baseweight.co
user-agent: curl/7.81.0
accept: */*
origin: https://baseweight.co
access-control-request-method: POST
access-control-request-headers: content-type
```

```http
HTTP/2 403 
alt-svc: h3=":443"; ma=2592000
content-type: application/json
date: Mon, 30 Nov 2026 00:05:12 GMT
server: uvicorn
via: 1.1 Caddy
content-length: 129

{"error":{"code":"invalid_request","message":"this origin may not call the API","request_id":"5441980f596e4608a939827e78aedb12"}}
```

Streaming: not implemented. `POST /v1/chat/stream` with a chat's body got `404` with `{"error":{"code":"invalid_request","message":"Not Found","request_id":"7ab2988c1b8d4fcb9ca55d54617b5dc7"}}`. The deployed `openapi.json` lists no such path, so there are no event names.

Rate limits: `/v1/chat` 20 per client per hour, from a call to `/v1/meta`; `/v1/compare` 7 per client per hour, counted apart from chats, from calls, when one client's first 7 comparisons in an hour were admitted and its 8th was refused.

- A client is the address Caddy puts in `X-Real-IP`, replacing any value the client sends, with an IPv6 address counted by its /64. The hour is any 3,600 s window. These come from `CLIENT_HEADER` and `CLIENT_PREFIX` in `app/api.py` and `HOUR_S` in `app/budget.py`, all at the deployed commit, and from `ops/Caddyfile`.
- `/v1/chat`: `GET /v1/meta` reports `limits.max_turns_per_hour: 20`, read from the limiter the route admits by.
- `/v1/compare`: from calls against the deployed service. No endpoint reports this limit, so it was counted: one client's comparisons in the hour, one sent by the live site's `/retrieval` page in Firefox and six more with curl from 00:06 UTC, the comparison under Contract among them, were each answered `200`, and its 8th, at 00:06:48 UTC, `429` `rate_limited` with `Retry-After: 3316`. The code gives the same figure: `COMPARISONS_PER_HOUR = 7` in `app/budget.py` at `53cdcc0`, from which the service builds the route's limiter at start.
- Past either limit the answer is `429` `rate_limited`. The deployed `openapi.json` describes its `Retry-After` header, an integer of seconds, as sent "always for this client's own limit, for the provider's when it gave them". A `429` can therefore come without one.
- A `429` from `/v1/chat`: after the chat under Contract, 19 chats past the term cap, each naming a different forged `X-Real-IP`, were answered `400` `invalid_request`, and a 21st, naming another, at 00:06:24 UTC, `429` `rate_limited` with `Retry-After: 3571`, what was left of the hour since that client's first chat. All 20 counted against one client, so Caddy replaces a value the client sends. Its body: `{"error":{"code":"rate_limited","message":"this client's hourly limit is reached","request_id":"abd04949bc004f9a8a2fb4310f0b22a8"}}`.

Retry window: script on a listed origin can read a `429`'s `Retry-After`, and it is the only header the service exposes. Every answer to a listed origin but a preflight carries `access-control-expose-headers: Retry-After`, and that header names nothing else, so script reads `Retry-After` beside the headers a browser hands any page, and no other.

- How it was read, at about 00:07 UTC, once the comparisons above had spent that client's hour: Playwright 1.59.1 opened each page below in Chromium 147.0.7727.15 and Firefox 148.0.2, from the same address, and the page's script sent `POST /v1/compare` with `fetch` and read `response.status`, `response.headers.get('Retry-After')` and the header names `response.headers` holds.
- What script read: `429` `rate_limited` on every page, with these values of `Retry-After`, the seconds until the first of that client's 7 comparisons left the hour:

| Page | Chromium 147.0.7727.15 | Firefox 148.0.2 |
|---|---|---|
| `https://www.baseweight.co/retrieval` | `3276` | `3267` |
| `http://127.0.0.1:8080/` | `3275` | `3265` |
| `https://baseweight.co/retrieval-service`, which landed on www's `/retrieval` | `3273` | `3264` |

- On each `429` script could read three header names, `content-length`, `content-type` and `retry-after`; `server`, `via` and `alt-svc` were on the wire and were not among them. The first reading, verbatim from the probe's output: `{"browser":"chromium 147.0.7727.15","page":"https://www.baseweight.co/retrieval","landed":"https://www.baseweight.co/retrieval","status":429,"retryAfter":"3276","readable":["content-length","content-type","retry-after"],"code":"rate_limited"}`.
- The pages at www ran under the site's own CSP, with no `bypassCSP`: its `connect-src` names `https://api.baseweight.co`, so the call left the page.
- From `http://localhost:8080`, served by the same server as `http://127.0.0.1:8080`, the call threw `TypeError` in both browsers, its preflight refused `403`.
- ADR 0065 records the first such run, of 2026-11-01.

Daily cap: $0.15 a day from midnight UTC, shared by both endpoints. 503 body: not observed. **The cap and both 503 bodies are from the code at the deployed commit, not from a call against the deployed service.**

- The cap, **from the code at the deployed commit, not from a call against the deployed service**: `app/budget.py` at `53cdcc0` sets `DAILY_CAP_USD = 0.15` and counts "Charges since midnight UTC", and both routes admit through that one cap in `app/api.py`. No endpoint reports the cap.
- No request here reached the cap, so none was answered `503`, and none was drawn on purpose.
- From a call: the deployed `openapi.json` describes `503` on `/v1/chat` and `/v1/compare` as "budget_exhausted: the service's daily spend cap or the model provider's spend limit is reached, which is not an outage", with the `Envelope` body below.
- The two bodies below, **from the code at the deployed commit, not from a call against the deployed service**: `failed()` in `app/api.py` at `53cdcc0` writes both in the same envelope as the `400`, `403` and `404` observed in this file, with no `Retry-After`. Its `request_id` is `uuid.uuid4().hex`, 32 lowercase hexadecimal digits new for each request, shown here as `…`. Both carry code `budget_exhausted`, so only `message` tells them apart.

The service's own daily cap, **from the code at the deployed commit, not from a call against the deployed service**:

```json
{"error":{"code":"budget_exhausted","message":"the service's daily spend cap is reached","request_id":"…"}}
```

The model provider's spend limit, **from the code at the deployed commit, not from a call against the deployed service**:

```json
{"error":{"code":"budget_exhausted","message":"the model provider's spend limit is reached","request_id":"…"}}
```

Human-verification challenge: none. The hostname resolves only to the instance's address. Every response came from `server: uvicorn` through `via: 1.1 Caddy`, with Caddy's `alt-svc: h3=":443"; ma=2592000`, and no header from any other proxy or challenge. Each scripted request below, with no cookie or token, was answered on its first try.

Uptime: always on. One container on one Lightsail instance serves every request, with no idle stop, suspension or trial.

- The container runs `baseweight-service:53cdcc090c82a31ef727aa55906601c18df970ed` with `--restart unless-stopped`, so Docker starts it again after a crash or a reboot, and both Docker and Caddy start at boot (`docker inspect`, `systemctl is-enabled`). It started at 23:48:17 UTC on 2026-11-29, listened 7.4 s later (`docker logs`), and had not restarted when the reads in this file were taken.
- A deploy restarts the service, and Caddy holds the requests that arrive meanwhile rather than answering `502`: it asks `GET /v1/health` on the instance every 2 s, sends nothing on while that fails, and sends each held request on once it answers (`ops/Caddyfile`). A request held 20 s without an answer is then answered `503` by Caddy, with an empty body and no CORS headers, so a page's `fetch` rejects as for a network error, **as seen against a stand-in server on the development machine running the same Caddy release, 2.11.9, not against the deployed service**. Two redeploys on 2026-11-30 were timed by health asked on the instance's loopback every 0.1 s and through Caddy once a second:
  - At 04:40 UTC, before the change, from commit `e144f0d`: the old container's last answer and the new one's first were 4.27 s apart, the new process listening 3.75 s after its container started, and 4 of 50 requests through Caddy were answered `502`, each within 0.33 s.
  - At 04:48 UTC, after it, from `e144f0d` with the change to `ops/Caddyfile` uncommitted, so that health reported `e144f0d11673118c701d8a1a9bf847a872c167f0-dirty`. The start woke Neon's suspended compute, and the answers were 8.44 s apart, the process listening 7.84 s after its container started. All 34 requests through Caddy, sent once a second from the moment the old container stopped, were answered `200`, the first nine in 1.30 to 9.30 s and the rest in a median of 0.29 s. One `POST /v1/chat`, sent 4.2 s after the new container started, was answered by the new process in 4.88 s: `400` `invalid_request`, for the empty query it was sent with so that it counted against no client's hour and called no model. Caddy's journal recorded no error.
  - Not covered, and not drawn: a request in flight when a deploy stops the old container, and one that arrives before Caddy's next check finds it gone, which came 1.41 s after the stop in the second redeploy and can come up to 2 s after it. By Caddy's documented retry rule a GET is then tried again and held, and a POST answered `502`.
- A quiet spell leaves the database's cache cold: Neon scales its compute to zero after 5 minutes without a query. By the code at the deployed commit, the first request through Caddy after 5 minutes without the database, whatever its route, `GET /v1/health` and `GET /v1/meta` included, is answered at once and starts reading the corpus back into the cache beside it, so the request the site sends as a page opens starts it; one sent to the service on the instance itself, as the deploy's health check is, starts none. A comparison sent a few seconds after that request can still find the cache in part cold; how many seconds was not measured on this host.

## Contract

**openapi.json.** Three fields, each with its source:

- **Path:** `GET https://api.baseweight.co/openapi.json`, from a call. The same schema is also committed as `openapi.json` at the service repository's root.
- **Generation date:** between 23:48:17 UTC on 2026-11-29, when the process started, and 00:05:10 UTC on 2026-11-30, when it served this copy.
  - The app generates the schema once per process, on first use, and keeps it (`contract()` in `app/api.py` at the deployed commit).
  - The process that served this copy started with its container at 23:48:17 UTC (`docker inspect`), and served it at 00:05:10 UTC by the response's `date` header.
- **git_sha:** `53cdcc090c82a31ef727aa55906601c18df970ed`, with no `-dirty` suffix, from a call.
  - It came from `GET /v1/health` to the same process, answered just before the schema was asked for, in the same second by both responses' `date` headers. The schema itself names no commit; its `info.version` is `"1"`.
  - It is the same process because one container serves, and it had not restarted since it started (`docker inspect`, restart count 0).

The served copy is OpenAPI 3.1.0, 9,871 bytes, sha256 `1f5decd86da99f8b67102c5f69a2a25e3d0d0e042eea2590551175e3fecd53f9`. Parsed, it equals the committed file, which holds the same JSON indented. That file's sha256 is `67d4c2b3ef947739f7dcc97418b43cc73179eb77e8848f9cbd2801f28377bba3`, and it last changed in commit `ec474ed` at 00:55 UTC on 2026-11-12, which dates the committed copy, not the served one.

**Rungs.** Served by `/v1/compare`: `closed_book`, `bm25`, `hybrid` and `full`, in that order. The real comparison below answered with those four, each with `error: null`, and the deployed `openapi.json`'s `Rung.name` allows exactly those four.

Rungs that cannot be served at all because they need vectors of their own: **none**. Established three ways, each named by its source:

- **From calls.** The served rungs are the four in the deployed `Rung.name` enum. In the real comparison, `bm25`, `hybrid` and `full` each cited chunk `64579`, the chunk the chat cited from the index whose `index_version` `/v1/health` reports.
- **From the code at the deployed commit, not from a call** (`git show 53cdcc0:` of `app/api.py`, `app/retrieval.py` and `ops/migrations/`):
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

A citation's `score` has a different scale on each rung, as the responses below show though the schema does not. The same chunk, `64579`, scored `61.051183656459415` on `bm25`, `0.03278688524590164` on `hybrid` and `0.9990131855010986` on `full` in the comparison below, and `0.9990131855010986` in the chat below.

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

A request outside them is answered `400`. `{"query": ""}` sent to `/v1/chat` got `{"error":{"code":"invalid_request","message":"query: String should have at least 1 character","request_id":"00b86facc97a447f8e9ed84a194c5330"}}`.

**Real requests and responses.** Sent with curl 7.81.0 over HTTP/2 from the development machine, with `Origin: https://www.baseweight.co` on all but `/openapi.json`. Each request is shown as curl reported sending it, and each response's headers and body as received.

### `GET /v1/health`

Answered at 00:05:10 UTC by its `date` header, in 0.32 s end to end.

```http
GET /v1/health HTTP/2
Host: api.baseweight.co
user-agent: curl/7.81.0
accept: */*
origin: https://www.baseweight.co
```

```http
HTTP/2 200 
access-control-allow-origin: https://www.baseweight.co
access-control-expose-headers: Retry-After
alt-svc: h3=":443"; ma=2592000
content-type: application/json
date: Mon, 30 Nov 2026 00:05:10 GMT
server: uvicorn
vary: Origin
via: 1.1 Caddy
content-length: 344

{"status":"ok","git_sha":"53cdcc090c82a31ef727aa55906601c18df970ed","index_version":"bc85b0eaf3fa0646bf3d4c94f86b48d72cc2a3ef4d3f9fb4aa6ab04b6b8f5d3f","generator_model":"openai/gpt-oss-120b","embedding_model":"Qwen/Qwen3-Embedding-0.6B","reranker_model":"Qwen/Qwen3-Reranker-0.6B","corpus":"kilt-wikipedia","doc_count":5787,"chunk_count":29907}
```

### `GET /v1/meta`

Answered at 00:05:10 UTC by its `date` header, in 0.30 s.

```http
GET /v1/meta HTTP/2
Host: api.baseweight.co
user-agent: curl/7.81.0
accept: */*
origin: https://www.baseweight.co
```

```http
HTTP/2 200 
access-control-allow-origin: https://www.baseweight.co
access-control-expose-headers: Retry-After
alt-svc: h3=":443"; ma=2592000
content-type: application/json
date: Mon, 30 Nov 2026 00:05:10 GMT
server: uvicorn
vary: Origin
via: 1.1 Caddy
content-length: 542

{"models":{"generator":{"id":"openai/gpt-oss-120b","license":"Apache-2.0"},"judge":{"id":"qwen/qwen3.8-27b","license":"Apache-2.0"},"embedding":{"id":"Qwen/Qwen3-Embedding-0.6B","license":"Apache-2.0"},"reranker":{"id":"Qwen/Qwen3-Reranker-0.6B","license":"Apache-2.0"}},"corpus":"kilt-wikipedia","attribution":"Modified passages from Wikipedia articles, under CC BY-SA 3.0: https://creativecommons.org/licenses/by-sa/3.0/","pipeline":"full","limits":{"max_turns_per_hour":20,"max_output_tokens":4096,"max_steps":1},"public_mode":"read_only"}
```

### `GET /openapi.json`

Answered at 00:05:10 UTC by its `date` header, in 0.42 s.

```http
GET /openapi.json HTTP/2
Host: api.baseweight.co
user-agent: curl/7.81.0
accept: */*
```

```http
HTTP/2 200 
alt-svc: h3=":443"; ma=2592000
content-type: application/json
date: Mon, 30 Nov 2026 00:05:10 GMT
server: uvicorn
vary: Origin
via: 1.1 Caddy
content-length: 9871

{"openapi":"3.1.0","info":{"title":"service","version":"1"},"paths":{"/v1/health":{"get":{"summary":"Health","operationId":"health_v1_health_get","responses":{"200":{"description":"Successful Response","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Health"}}}},"500":{"description":"internal: the service failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}}}}},"/v1/meta":{"get":{"summary":"Meta","operationId":"meta_v1_meta_get","responses":{"200":{"description":"Successful Response","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Meta"}}}},"500":{"description":"internal: the service failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}}}}},"/v1/chat":{"post":{"summary":"Chat","operationId":"chat_v1_chat_post","requestBody":{"content":{"application/json":{"schema":{"$ref":"#/components/schemas/ChatRequest"}}},"required":true},"responses":{"200":{"description":"Successful Response","content":{"application/json":{"schema":{"$ref":"#/components/schemas/ChatResponse"}}}},"400":{"description":"invalid_request: the body is not one the request schema allows","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"429":{"description":"rate_limited: this client's hourly limit is reached, or the model provider is rate limiting the service","headers":{"Retry-After":{"description":"Seconds to wait: always for this client's own limit, for the provider's when it gave them","schema":{"type":"integer"}}},"content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"500":{"description":"internal: the service failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"502":{"description":"upstream_error: the generator, the judge, the embedder, the reranker or their provider failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"503":{"description":"budget_exhausted: the service's daily spend cap or the model provider's spend limit is reached, which is not an outage","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}}}}},"/v1/compare":{"post":{"summary":"Compare","operationId":"compare_v1_compare_post","requestBody":{"content":{"application/json":{"schema":{"$ref":"#/components/schemas/CompareRequest"}}},"required":true},"responses":{"200":{"description":"Successful Response","content":{"application/json":{"schema":{"$ref":"#/components/schemas/CompareResponse"}}}},"400":{"description":"invalid_request: the body is not one the request schema allows","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"429":{"description":"rate_limited: this client's hourly limit is reached, or the model provider is rate limiting the service","headers":{"Retry-After":{"description":"Seconds to wait: always for this client's own limit, for the provider's when it gave them","schema":{"type":"integer"}}},"content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"500":{"description":"internal: the service failed","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}},"503":{"description":"budget_exhausted: the service's daily spend cap or the model provider's spend limit is reached, which is not an outage","content":{"application/json":{"schema":{"$ref":"#/components/schemas/Envelope"}}}}}}}},"components":{"schemas":{"ChatRequest":{"properties":{"query":{"type":"string","maxLength":2000,"minLength":1,"pattern":"^[^\\x00]*$","title":"Query"},"session_id":{"anyOf":[{"type":"string","maxLength":128},{"type":"null"}],"title":"Session Id"},"top_k":{"anyOf":[{"type":"integer","maximum":8.0,"minimum":1.0},{"type":"null"}],"title":"Top K"}},"additionalProperties":false,"type":"object","required":["query"],"title":"ChatRequest"},"ChatResponse":{"properties":{"answer":{"type":"string","title":"Answer"},"citations":{"items":{"$ref":"#/components/schemas/Citation"},"type":"array","title":"Citations"},"citation_supported_ratio":{"anyOf":[{"type":"number"},{"type":"null"}],"title":"Citation Supported Ratio"},"trace_id":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"Trace Id"},"model":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"Model"},"index_version":{"type":"string","title":"Index Version"},"usage":{"$ref":"#/components/schemas/Usage"},"latency_ms":{"type":"integer","title":"Latency Ms"},"charged_usd":{"anyOf":[{"type":"number"},{"type":"null"}],"title":"Charged Usd"}},"type":"object","required":["answer","citations","citation_supported_ratio","trace_id","model","index_version","usage","latency_ms"],"title":"ChatResponse"},"Citation":{"properties":{"marker":{"type":"string","title":"Marker"},"chunk_id":{"type":"string","title":"Chunk Id"},"source_doc_id":{"type":"string","title":"Source Doc Id"},"page_title":{"type":"string","title":"Page Title"},"url":{"type":"string","title":"Url"},"snippet":{"type":"string","title":"Snippet"},"score":{"type":"number","title":"Score"},"supported":{"type":"boolean","title":"Supported"}},"type":"object","required":["marker","chunk_id","source_doc_id","page_title","url","snippet","score","supported"],"title":"Citation"},"CompareRequest":{"properties":{"query":{"type":"string","maxLength":2000,"minLength":1,"pattern":"^[^\\x00]*$","title":"Query"},"session_id":{"anyOf":[{"type":"string","maxLength":128},{"type":"null"}],"title":"Session Id"}},"additionalProperties":false,"type":"object","required":["query"],"title":"CompareRequest"},"CompareResponse":{"properties":{"rungs":{"items":{"$ref":"#/components/schemas/Rung"},"type":"array","title":"Rungs"},"trace_id":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"Trace Id"},"latency_ms":{"type":"integer","title":"Latency Ms"}},"type":"object","required":["rungs","trace_id","latency_ms"],"title":"CompareResponse"},"Envelope":{"properties":{"error":{"$ref":"#/components/schemas/Error"}},"type":"object","required":["error"],"title":"Envelope"},"Error":{"properties":{"code":{"type":"string","enum":["rate_limited","budget_exhausted","invalid_request","upstream_error","internal"],"title":"Code"},"message":{"type":"string","title":"Message"},"request_id":{"type":"string","title":"Request Id"}},"type":"object","required":["code","message","request_id"],"title":"Error"},"Health":{"properties":{"status":{"type":"string","const":"ok","title":"Status"},"git_sha":{"type":"string","title":"Git Sha"},"index_version":{"type":"string","title":"Index Version"},"generator_model":{"type":"string","title":"Generator Model"},"embedding_model":{"type":"string","title":"Embedding Model"},"reranker_model":{"type":"string","title":"Reranker Model"},"corpus":{"type":"string","title":"Corpus"},"doc_count":{"type":"integer","title":"Doc Count"},"chunk_count":{"type":"integer","title":"Chunk Count"}},"type":"object","required":["status","git_sha","index_version","generator_model","embedding_model","reranker_model","corpus","doc_count","chunk_count"],"title":"Health"},"Limits":{"properties":{"max_turns_per_hour":{"anyOf":[{"type":"integer"},{"type":"null"}],"title":"Max Turns Per Hour"},"max_output_tokens":{"type":"integer","title":"Max Output Tokens"},"max_steps":{"type":"integer","title":"Max Steps"}},"type":"object","required":["max_turns_per_hour","max_output_tokens","max_steps"],"title":"Limits"},"Meta":{"properties":{"models":{"$ref":"#/components/schemas/Models"},"corpus":{"type":"string","title":"Corpus"},"attribution":{"type":"string","title":"Attribution"},"pipeline":{"type":"string","const":"full","title":"Pipeline"},"limits":{"$ref":"#/components/schemas/Limits"},"public_mode":{"type":"string","const":"read_only","title":"Public Mode"}},"type":"object","required":["models","corpus","attribution","pipeline","limits","public_mode"],"title":"Meta"},"Model":{"properties":{"id":{"type":"string","title":"Id"},"license":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"License"}},"type":"object","required":["id","license"],"title":"Model"},"Models":{"properties":{"generator":{"$ref":"#/components/schemas/Model"},"judge":{"$ref":"#/components/schemas/Model"},"embedding":{"$ref":"#/components/schemas/Model"},"reranker":{"$ref":"#/components/schemas/Model"}},"type":"object","required":["generator","judge","embedding","reranker"],"title":"Models"},"Rung":{"properties":{"name":{"type":"string","enum":["closed_book","bm25","hybrid","full"],"title":"Name"},"label":{"type":"string","title":"Label"},"answer":{"anyOf":[{"type":"string"},{"type":"null"}],"title":"Answer"},"citations":{"items":{"$ref":"#/components/schemas/Citation"},"type":"array","title":"Citations"},"passage_titles":{"items":{"type":"string"},"type":"array","title":"Passage Titles"},"stages":{"items":{"$ref":"#/components/schemas/Stage"},"type":"array","title":"Stages"},"latency_ms":{"type":"integer","title":"Latency Ms"},"usage":{"$ref":"#/components/schemas/Usage"},"error":{"anyOf":[{"$ref":"#/components/schemas/Error"},{"type":"null"}]},"charged_usd":{"anyOf":[{"type":"number"},{"type":"null"}],"title":"Charged Usd"}},"type":"object","required":["name","label","answer","citations","passage_titles","stages","latency_ms","usage","error"],"title":"Rung"},"Stage":{"properties":{"name":{"type":"string","enum":["rewrite","embed","dense","bm25","fuse","rerank","generate","verify"],"title":"Name"},"runs":{"type":"boolean","title":"Runs"}},"type":"object","required":["name","runs"],"title":"Stage"},"Usage":{"properties":{"input_tokens":{"anyOf":[{"type":"integer"},{"type":"null"}],"title":"Input Tokens"},"output_tokens":{"anyOf":[{"type":"integer"},{"type":"null"}],"title":"Output Tokens"},"cost_usd":{"anyOf":[{"type":"number"},{"type":"null"}],"title":"Cost Usd"}},"type":"object","required":["input_tokens","output_tokens","cost_usd"],"title":"Usage"}}}}
```

### `POST /v1/chat`

Answered at 00:05:55 UTC by its `date` header, in 4.62 s end to end.

```http
POST /v1/chat HTTP/2
Host: api.baseweight.co
user-agent: curl/7.81.0
accept: */*
origin: https://www.baseweight.co
content-type: application/json
content-length: 111

{"query": "Which piece did Ludwig van Beethoven publish in 1801 that was dedicated to Count Moritz von Fries?"}
```

```http
HTTP/2 200 
access-control-allow-origin: https://www.baseweight.co
access-control-expose-headers: Retry-After
alt-svc: h3=":443"; ma=2592000
content-type: application/json
date: Mon, 30 Nov 2026 00:05:55 GMT
server: uvicorn
vary: Origin
via: 1.1 Caddy
content-length: 1622

{"answer":"Beethoven published his Violin Sonata No. 5 in F major, Op. 24 (the \"Spring Sonata\") in 1801, and it was dedicated to Count Moritz von Fries.[c1]","citations":[{"marker":"c1","chunk_id":"64579","source_doc_id":"3441","page_title":"Violin Sonata No. 5 (Beethoven)","url":"https://en.wikipedia.org/wiki/Violin_Sonata_No._5_(Beethoven)","snippet":"Violin Sonata No. 5 (Beethoven)\nThe Violin Sonata No. 5 in F major, Opus 24, is a violin sonata by Ludwig van Beethoven. It is often known as the \"Spring Sonata\" (\"Frühlingssonate\"), and was published in 1801. It was dedicated to Count Moritz von Fries, a patron to whom Beethoven also dedicated two other works of the same year—the C major string quintet and the fourth violin sonata—as well as his later seventh symphony.\nThe work is in four movements:\n1. \"Allegro\"\n2. \"Adagio molto espressivo\"\n3. \"Scherzo: Allegro molto\"\n4. \"Rondo: Allegro ma non troppo\"\nThe \"Scherzo\" and its trio are particularly brief. The entire sonata takes approximately 22 minutes to perform. The name \"Spring Sonata\" was given to it after Beethoven's death.\nThe \"Allegro\" movement is featured in the stage show \"Fame\" and in the syllabus of grade 8 of ABRSM's bowed strings exam from 2016 till 2019.","score":0.9990131855010986,"supported":true}],"citation_supported_ratio":1.0,"trace_id":"4b4d91683b981afa827789372a96e161","model":"openai/gpt-oss-120b","index_version":"bc85b0eaf3fa0646bf3d4c94f86b48d72cc2a3ef4d3f9fb4aa6ab04b6b8f5d3f","usage":{"input_tokens":3397,"output_tokens":752,"cost_usd":0.00138488},"latency_ms":4070,"charged_usd":0.00138488}
```

### `POST /v1/compare`

Answered at 00:06:25 UTC by its `date` header, in 3.21 s end to end.

```http
POST /v1/compare HTTP/2
Host: api.baseweight.co
user-agent: curl/7.81.0
accept: */*
origin: https://www.baseweight.co
content-type: application/json
content-length: 111

{"query": "Which piece did Ludwig van Beethoven publish in 1801 that was dedicated to Count Moritz von Fries?"}
```

```http
HTTP/2 200 
access-control-allow-origin: https://www.baseweight.co
access-control-expose-headers: Retry-After
alt-svc: h3=":443"; ma=2592000
content-type: application/json
date: Mon, 30 Nov 2026 00:06:25 GMT
server: uvicorn
vary: Origin
via: 1.1 Caddy
content-length: 6841

{"rungs":[{"name":"closed_book","label":"No search: the model answers from what it learned in training, and cites nothing.","answer":"Beethoven’s String Quintet in C minor, Op. 29, which was published in 1801, was dedicated to Count Moritz von Fries.","citations":[],"passage_titles":[],"stages":[{"name":"rewrite","runs":false},{"name":"embed","runs":false},{"name":"dense","runs":false},{"name":"bm25","runs":false},{"name":"fuse","runs":false},{"name":"rerank","runs":false},{"name":"generate","runs":true},{"name":"verify","runs":false}],"latency_ms":699,"usage":{"input_tokens":565,"output_tokens":287,"cost_usd":0.00025695},"error":null,"charged_usd":0.00025695},{"name":"bm25","label":"Keyword search: the passages sharing most of the question's words, ranked by BM25.","answer":"Beethoven's Violin Sonata No. 5 in F major, Opus 24, published in 1801, was dedicated to Count Moritz von Fries.[c1]","citations":[{"marker":"c1","chunk_id":"64579","source_doc_id":"3441","page_title":"Violin Sonata No. 5 (Beethoven)","url":"https://en.wikipedia.org/wiki/Violin_Sonata_No._5_(Beethoven)","snippet":"Violin Sonata No. 5 (Beethoven)\nThe Violin Sonata No. 5 in F major, Opus 24, is a violin sonata by Ludwig van Beethoven. It is often known as the \"Spring Sonata\" (\"Frühlingssonate\"), and was published in 1801. It was dedicated to Count Moritz von Fries, a patron to whom Beethoven also dedicated two other works of the same year—the C major string quintet and the fourth violin sonata—as well as his later seventh symphony.\nThe work is in four movements:\n1. \"Allegro\"\n2. \"Adagio molto espressivo\"\n3. \"Scherzo: Allegro molto\"\n4. \"Rondo: Allegro ma non troppo\"\nThe \"Scherzo\" and its trio are particularly brief. The entire sonata takes approximately 22 minutes to perform. The name \"Spring Sonata\" was given to it after Beethoven's death.\nThe \"Allegro\" movement is featured in the stage show \"Fame\" and in the syllabus of grade 8 of ABRSM's bowed strings exam from 2016 till 2019.","score":61.051183656459415,"supported":true}],"passage_titles":["Violin Sonata No. 5 (Beethoven)","Symphony No. 7 (Beethoven)","Macroeconomics","524 Fidelio","Grace Jane Wallace","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Hermann Göring"],"stages":[{"name":"rewrite","runs":false},{"name":"embed","runs":false},{"name":"dense","runs":false},{"name":"bm25","runs":true},{"name":"fuse","runs":false},{"name":"rerank","runs":false},{"name":"generate","runs":true},{"name":"verify","runs":true}],"latency_ms":1990,"usage":{"input_tokens":3015,"output_tokens":451,"cost_usd":0.0011391},"error":null,"charged_usd":0.0011391},{"name":"hybrid","label":"Keyword and meaning search: BM25 and embedding similarity fused, with no rewrite or rerank.","answer":"Beethoven published the Violin Sonata No. 5 in F major, Op. 24, in 1801 and dedicated it to Count Moritz von Fries.[c1]","citations":[{"marker":"c1","chunk_id":"64579","source_doc_id":"3441","page_title":"Violin Sonata No. 5 (Beethoven)","url":"https://en.wikipedia.org/wiki/Violin_Sonata_No._5_(Beethoven)","snippet":"Violin Sonata No. 5 (Beethoven)\nThe Violin Sonata No. 5 in F major, Opus 24, is a violin sonata by Ludwig van Beethoven. It is often known as the \"Spring Sonata\" (\"Frühlingssonate\"), and was published in 1801. It was dedicated to Count Moritz von Fries, a patron to whom Beethoven also dedicated two other works of the same year—the C major string quintet and the fourth violin sonata—as well as his later seventh symphony.\nThe work is in four movements:\n1. \"Allegro\"\n2. \"Adagio molto espressivo\"\n3. \"Scherzo: Allegro molto\"\n4. \"Rondo: Allegro ma non troppo\"\nThe \"Scherzo\" and its trio are particularly brief. The entire sonata takes approximately 22 minutes to perform. The name \"Spring Sonata\" was given to it after Beethoven's death.\nThe \"Allegro\" movement is featured in the stage show \"Fame\" and in the syllabus of grade 8 of ABRSM's bowed strings exam from 2016 till 2019.","score":0.03278688524590164,"supported":true}],"passage_titles":["Violin Sonata No. 5 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","524 Fidelio","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","George Farquhar Graham"],"stages":[{"name":"rewrite","runs":false},{"name":"embed","runs":true},{"name":"dense","runs":true},{"name":"bm25","runs":true},{"name":"fuse","runs":true},{"name":"rerank","runs":false},{"name":"generate","runs":true},{"name":"verify","runs":true}],"latency_ms":1814,"usage":{"input_tokens":2829,"output_tokens":299,"cost_usd":0.00088605},"error":null,"charged_usd":0.00088605},{"name":"full","label":"The served pipeline: the question split into searches, keyword and meaning search fused, then reranked.","answer":"Beethoven published his Violin Sonata No. 5 in F major, Op. 24 (the “Spring Sonata”) in 1801, and it was dedicated to Count Moritz von Fries.[c1]","citations":[{"marker":"c1","chunk_id":"64579","source_doc_id":"3441","page_title":"Violin Sonata No. 5 (Beethoven)","url":"https://en.wikipedia.org/wiki/Violin_Sonata_No._5_(Beethoven)","snippet":"Violin Sonata No. 5 (Beethoven)\nThe Violin Sonata No. 5 in F major, Opus 24, is a violin sonata by Ludwig van Beethoven. It is often known as the \"Spring Sonata\" (\"Frühlingssonate\"), and was published in 1801. It was dedicated to Count Moritz von Fries, a patron to whom Beethoven also dedicated two other works of the same year—the C major string quintet and the fourth violin sonata—as well as his later seventh symphony.\nThe work is in four movements:\n1. \"Allegro\"\n2. \"Adagio molto espressivo\"\n3. \"Scherzo: Allegro molto\"\n4. \"Rondo: Allegro ma non troppo\"\nThe \"Scherzo\" and its trio are particularly brief. The entire sonata takes approximately 22 minutes to perform. The name \"Spring Sonata\" was given to it after Beethoven's death.\nThe \"Allegro\" movement is featured in the stage show \"Fame\" and in the syllabus of grade 8 of ABRSM's bowed strings exam from 2016 till 2019.","score":0.9990131855010986,"supported":true}],"passage_titles":["Violin Sonata No. 5 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)","Symphony No. 7 (Beethoven)"],"stages":[{"name":"rewrite","runs":true},{"name":"embed","runs":true},{"name":"dense","runs":true},{"name":"bm25","runs":true},{"name":"fuse","runs":true},{"name":"rerank","runs":true},{"name":"generate","runs":true},{"name":"verify","runs":true}],"latency_ms":2738,"usage":{"input_tokens":3401,"output_tokens":384,"cost_usd":0.00132088},"error":null,"charged_usd":0.00132088}],"trace_id":"bb24185b52314fdbce9ce71b5610cbda","latency_ms":2742}
```

**Deployed counts.** `chunk_count` `29907` and `index_version` `bc85b0eaf3fa0646bf3d4c94f86b48d72cc2a3ef4d3f9fb4aa6ab04b6b8f5d3f`, with `doc_count` `5787`, from `/v1/health` above. The chat's `index_version` is the same.

## Attribution

The required CC BY-SA attribution string for the site footer, exactly as the deployed service returned it:

```text
Modified passages from Wikipedia articles, under CC BY-SA 3.0: https://creativecommons.org/licenses/by-sa/3.0/
```

- **Command:** `curl -sS -v --max-time 150 -D meta.headers -o meta.body -w '%{http_code} %{time_total} %{remote_ip} %{http_version}\n' -H 'Origin: https://www.baseweight.co' https://api.baseweight.co/v1/meta`. It was answered `200` at 00:05:10 UTC on 2026-11-30 by its `date` header, in 0.30 s. The saved files' paths are shortened here.
- The string is that response's `attribution` field, copied out of the saved body by script rather than retyped. The whole response is pasted under `GET /v1/meta` in Contract.
- The passages' authors are credited only by each citation's link, the credit Wikipedia's terms of use let them be given, which the string no longer describes. Wherever the site shows a passage, it shows that citation's `page_title` and links its `url`, the article whose history lists them (ADR 0066).

## Results

ABSENT. No measured evaluation run has finished, so no `results/latest.json` exists to read.

- The service repository has no `results/` directory, and no commit on any branch has touched one (`git log --all -- results/`).
- No code in the repository writes `latest.json`, and the Makefile has no evaluation target.
- `evals/` holds only the committed question set.

## Known gaps

- No `503` was drawn. The two bodies under Daily cap are **from the code at the deployed commit, not from a call against the deployed service**.
- Both `429`s were drawn by spending one client's hour: `/v1/chat`'s under Rate limits, `/v1/compare`'s under Retry window.
- The daily cap of $0.15 is **from the code at the deployed commit, not from a call against the deployed service**: no endpoint reports it, and no request here reached it.
- No `500`, `502` or `413` was drawn, and no rung failed, so a failed rung's `error` object, its `null` `answer` and its `stages` were not seen.
- The deployed code keeps the daily cap's and the hourly limits' counts in the process's memory, so each start, at a deploy or a restart, begins them at zero. Not exercised here.
- By the deployed code, a start that the service's own startup checks refuse exits before the service listens, so no request is served until the cause is fixed and the service redeployed. Not exercised.
- During a deploy, a `POST` running when the old container is stopped, or arriving in the up to 2 s before Caddy's next check finds it gone, is answered `502` by Caddy, as Uptime sets out. The project owner has accepted this for now: `ops/deploy.sh` does not wait for running requests before it stops the container. Not drawn.
- Of the two traces above, the 50% sampling keeps the chat's and drops the comparison's, by its rule computed on their ids, and Langfuse Cloud held 11 observations for the chat's and none for the comparison's.
- The latencies above are single requests, not a distribution.
