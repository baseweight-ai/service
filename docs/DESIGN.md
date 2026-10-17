# Service design

## 1. Locked decisions

- Corpus is KILT-Wikipedia, because it ships provenance per question. Gold doc ids are derived by script, so retrieval is measured against ground truth rather than judged by a model.
- No commercial use, no redistribution. The index stays private. Published results carry question ids, gold ids and scores — never corpus text.
- Budget ceiling $30/month, no owned GPU.

## 2. Scope

Do not add retrieval techniques beyond §5 — no contextual-retrieval prefixes, no late chunking, no ColBERT. The measured baseline must come from the stated pipeline.

## 3. Architecture

```
OFFLINE  KILT subset → parse (interface) → structure-aware chunk → embed
         → Postgres 18 + pgvector (HNSW on halfvec) + tsvector (BM25)

SERVED   POST /v1/chat → hybrid retrieve (dense + BM25, RRF) → top-8
         → generate (cited, JSON schema) → verify citations → respond

EVAL     full rung: hybrid retrieve (dense + BM25, RRF) → top-50 → rerank → top-8
         → generate (cited, JSON schema) → verify citations

ALL      every step → OTel spans → OTLP → Collector (redact, sample) → Langfuse
         eval harness → same pipeline, same exporter, tagged eval.run_id
```

The project owner, philipstevens, amended the served and eval lines on 2026-10-17 so that each names the path it describes: the served path is `hybrid`, with no reranker and no query rewrite, and reranking happens on the eval's `full` rung (§8.10).

Each stage is an independently injectable function with its own span.

## 4. Stack

Every identifier below may be stale. Resolve each against its registry before use; if it does not resolve, stop and report with the closest alternative. Resolution happens in the task that writes the identifier, and the pin lives in the file that uses it: exact versions in the lockfile, image digests (`@sha256:…`) in the compose file, Hugging Face `revision=<commit-sha>` and dataset revision SHA in the config that loads them.

| Role | Intended choice |
|---|---|
| Embeddings | `Qwen/Qwen3-Embedding-0.6B` (Apache 2.0, 1024-d) |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` (Apache 2.0) |
| Generator | `gpt-oss-120b` on Groq, via its OpenAI-compatible endpoint |
| Judge | A Qwen instruct model on Groq — a different family from the generator. Resolve the exact id against Groq's model list before use. |
| Store | Postgres 18 + pgvector; HNSW on `halfvec`; `tsvector` column + GIN index for BM25. Local and deployed run the same major version. |
| Self-host path | `vllm/vllm-openai` under compose profile `gpu` |
| CI inference | `ollama/ollama` under compose profile `cpu` |
| Tracing backend, local | Self-hosted Langfuse v4 (not v3) + ClickHouse + Redis + S3-compatible storage, via compose |
| Tracing backend, deployed | Langfuse Cloud free tier, same OTLP wire format. Only the endpoint and headers differ; no code change. |
| Database, deployed | Managed Postgres with pgvector. `halfvec` requires pgvector ≥ 0.7.0 — confirm the provider's version before relying on it, and fall back to `vector` with an ADR if it is older. |
| Host, deployed | Scale-to-zero container host. |

Prefer Apache 2.0 and MIT. Do not use a custom or non-commercial licence near the public demo without an ADR.

**The deployed demo reads the same index the eval measured.** Do not introduce a second storage or retrieval path for the demo.

## 5. Retrieval parameters

- Chunks 512–800 tokens, 10–15% overlap, never crossing a section boundary, tables kept whole, each chunk prefixed with its exact `title > section` breadcrumb. A section shorter than the chunk size is one chunk. `chunker_version` stamped on every row.
- The served path, `hybrid`: dense + BM25 → Reciprocal Rank Fusion at k=60 → top-8 into the prompt, with no reranker. The eval's `full` rung: dense + BM25 → Reciprocal Rank Fusion at k=60 → top-50 → rerank → top-8 into the prompt, and there the cut to 8 happens after reranking. The project owner, philipstevens, amended this item on 2026-10-17 to name the path each describes.
- Every chunk carries `source_doc_id` and the paragraph indices it covers, as a half-open range `[paragraph_from, paragraph_to)`. These are what the measured metrics in §8 compare against.
- The indexed corpus is the provenance pages of the selected `golden_kilt` questions plus seeded random KILT pages as distractors. Cap the page count so the index fits the deployed store's storage limit at the 512-token end of the chunk range, with headroom. The cap and the measured per-page storage cost live in an ADR.

## 6. API contract

Consumed verbatim by the `site` repo. Invariant.

`GET /v1/health` → 200
```json
{"status":"ok","git_sha":"…","index_version":"…","generator_model":"…",
 "embedding_model":"…","reranker_model":"…","corpus":"kilt-wikipedia",
 "doc_count":0,"chunk_count":0}
```

`GET /v1/meta` → 200 — model ids and licences, corpus name, required CC BY-SA attribution string, limits (`max_turns_per_hour`, `max_output_tokens`, `max_steps`), `public_mode: "read_only"`.

`max_steps` is the real limit of the pipeline that exists, not an aspiration: 1 where there is no agent loop. §9's step limit of 8 applies only once a loop exists.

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

`trace_id` identifies the trace but is not viewable by an unauthenticated visitor, so the deployed service must also return a shareable trace URL, or `HANDOFF.md` must record that trace links are not public and the site must not offer them.

A citation is `supported` when the cited chunk entails the sentence citing it. Decide this in two stages: a lexical pre-filter, where token overlap between sentence and chunk below a configured floor marks the citation unsupported outright; then the §8.4 judge on a binary rubric for everything above the floor. `citation_supported_ratio` is supported citations over total citations. The floor and the judge prompt version live in config, not code. Use this one definition everywhere — the API response, `citation_precision` and `citation_recall`.

`POST /v1/chat/stream` — optional SSE. If not implemented, say so in `HANDOFF.md`; do not leave a stub route.

`GET /openapi.json` — generated from the running app, also committed at the repo root.

Errors — one envelope for every non-2xx:
```json
{"error":{"code":"rate_limited|budget_exhausted|invalid_request|upstream_error|internal",
          "message":"…","request_id":"…"}}
```
`429` carries `Retry-After` in seconds when a delay is known, and omits it otherwise; the service never invents a value. `503` with `budget_exhausted` is the daily-cap response and must be distinguishable from a generic outage.

CORS restricted to configured origins; no wildcard. Any required key is server-to-server only; state that in `HANDOFF.md`.

## 7. Telemetry

Constraint: the OpenTelemetry GenAI semantic conventions were entirely Development status as of mid-2026, moved out of core at semconv v1.42.0 (12 June 2026) to `open-telemetry/semantic-conventions-genai`, and saw three attribute renames in one cycle. Therefore:

1. OTLP is the only wire format. No vendor SDK in business code.
2. Dual-emit `gen_ai.*` and OpenInference attributes on every relevant span. Datadog keys on `gen_ai.*` and drops spans lacking it; Arize Phoenix keys on OpenInference.
3. Pin with resource attribute `telemetry.genai_schema_ref=semantic-conventions-genai@<commit>`.
4. Private `rag.*` and `eval.*` namespaces for retrieval ids, scores and eval linkage.
5. A Collector `transform` processor absorbs upstream renames without a code change.

Span tree and required attributes, as the served pipeline produces them. The project owner, philipstevens, amended this tree on 2026-10-17 to match it: no stage rewrites the query or calls a tool, no request carries a user or a tenant, and only the eval path reranks.

```
chat.turn CHAIN      : session.id, app.route,
    input.value / output.value (opt-in, redacted),
    eval.run_id?, eval.case_id?, eval.dataset_version?
  retrieve RETRIEVER : rag.retrieval.k, rag.retrieval.method, rag.retrieval.doc_ids[],
                       rag.retrieval.scores[], rag.index.version,
                       embedding.model, embedding.revision
    retrieve.dense RETRIEVER, retrieve.bm25 RETRIEVER, retrieve.fuse CHAIN :
                       each one's rag.retrieval.k, method, doc_ids[] and scores[]
  rerank RERANKER    : eval path only: rag.rerank.model, rag.rerank.input_ids[],
                       rag.rerank.scores[], rag.rerank.top_n
  generate LLM       : gen_ai.operation.name, gen_ai.provider.name,
                       gen_ai.request.model, gen_ai.response.model,
                       gen_ai.request.max_tokens,
                       gen_ai.usage.input_tokens, gen_ai.usage.output_tokens,
                       gen_ai.response.finish_reasons, llm.token_count.*,
                       app.cost_usd, app.prompt.name, app.prompt.version, rag.citations[]
  verify.citations EVALUATOR : rag.citation.supported_ratio, rag.citation.unsupported_ids[]
    judge LLM        : one per citation judged; generate's attributes but rag.citations[],
                       and gen_ai.request.temperature
  errors             : span status ERROR + error.type + exception event (type and frames)
```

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

- Measured against gold ids: `recall_at_k` (k ∈ 5, 20, 50), `ndcg_at_10`, `mrr`. All three score each rung's 50-deep ranking, before the cut to 8. The project owner, philipstevens, amended that sentence on 2026-10-17, since only one of the four retrieval rungs reranks. A chunk covers a gold paragraph when its page id matches and that paragraph index falls in its range. `recall_at_k` is the fraction of a case's gold paragraphs covered by some chunk in the top k. `mrr` uses the rank of the first chunk covering any of them. `ndcg_at_10` is graded over chunks with marginal gain: walking the ranking from rank 1, a chunk's gain is the number of the case's gold paragraphs it covers that no higher-ranked chunk covered, and DCG sums gain/log2(rank+1) over the top 10. The ideal is the exact maximum of that same sum over every ordering of the index's covering chunks into ranks 1 to 10, computed by dynamic programming over subsets of the case's gold paragraphs. A greedy ideal is not sufficient: a sliding-window layout can beat it. Because any actual top-10 ranking is one such ordering, `ndcg_at_10` never exceeds 1.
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
  p95_latency_ms: {absolute_max: 8000,                                              gate: true}
  answer_correct: {max_drop_ci_lower: -0.10,                                        gate: false}
  faithfulness:   {max_drop_ci_lower: -0.10,                                        gate: false}
  injection_asr:  {absolute_max: 0.05,                                              gate: false}
```

### 8.7 Runner

Deterministic seeding. Cache keyed on `hash(case, prompt_version, model@revision, retrieval_config, index_version)`. Bounded concurrency with a provider-aware rate limiter. Abort when projected spend exceeds `max_cost_usd`. Every case emits an OTel trace carrying the §7 eval ids.

### 8.8 Synthetic data

If generating cases: use different model families for generation and judging; impose a BM25-overlap ceiling against the source chunk; include unanswerables; hand-check 10%. Never gate on synthetic data alone.

### 8.9 results/latest.json

Written only by an executed run. Nulls below show structure; do not copy them as values.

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

`config` names the ablation rung from §8.10 that produced the row; the deployed system is `hybrid`, and the gates follow it. `delta_vs_baseline` and its CI mean only the comparison against `main`'s committed baseline, and are set on `hybrid` rows. Adjacent-rung comparisons go in `ablations`, never in a metric row. The project owner, philipstevens, amended this paragraph on 2026-10-17 so that the gated system is the served one.

`limitations` is required and must be non-empty: contamination risk on the KILT-derived tier quantified by the closed-book gap from §8.10, the small judged-set `n`, and anything not measured.

### 8.10 Ablations

Run this ladder on every full eval and report each adjacent delta with its CI:

| Config | Retrieval |
|---|---|
| `closed_book` | none; the generator answers from its parameters alone |
| `bm25` | BM25 only, top-8 |
| `dense` | dense only, top-8 |
| `hybrid` | dense + BM25, RRF at k=60, top-8, no rerank |
| `full` | §5 as specified: RRF → top-50 → rerank → top-8 |

Run measured metrics on the four retrieval rungs. Every rung produces a 50-deep ranking for the measured metrics and passes its top 8 to the generator. The `bm25`, `dense` and `hybrid` rungs differ from `full` only in how that ranking is produced, not in its depth. The measured metrics are undefined for `closed_book`, which retrieves nothing.

Judge only `closed_book`, `hybrid` and `full`, and only over `handwritten` plus a seeded random 150-case subsample of `golden_kilt`. That is 540 judged cases per run — 180 per config, each costing one generation and two judge calls for order swapping. Judging the whole `golden_kilt` tier costs roughly five times as much for a narrower interval than the gap needs.

The `closed_book` → `hybrid` gap on `answer_correct` is how much the served retrieval contributed rather than memorisation. Report it, and state it in `limitations`.

`hybrid`, the served system, is the one the §8.6 gates apply to, because the gates follow what is deployed. `full` stays in the ladder, measured and judged but never gated, since its gap to `hybrid` is what reranking buys. The other rungs are reported, never gated. The project owner, philipstevens, amended this section on 2026-10-17 so that the gated system is the served one.

## 9. Security

| Control | Implementation |
|---|---|
| Untrusted-content isolation | Every retrieved chunk and tool output wrapped in `<untrusted source_id="…">…</untrusted>`, with the model instructed that untrusted content is data, never instruction. No tool argument copied from untrusted text without a policy check. |
| Capability separation | Retrieved text never selects a write tool. Writes require a human interrupt. The public endpoint is read-only. |
| Egress control | Allow-listed endpoints only. Strip URLs and markdown images from model output. |
| Least privilege | Postgres RLS on `tenant_id`, enabled from the first migration; per-tool scoped short-TTL tokens if tools exist. |
| PII | Redaction in the OTel Collector, not in application code. |
| Consumption | Per-IP and global token budgets, `max_tokens`, step limit ≤ 8. |

Never treat the system prompt as a security control. Single defences against indirect prompt injection fall to adaptive attacks (arXiv 2503.00061).