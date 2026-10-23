# 0032. The smoke test's ceiling

## Context

The smoke test, `tests/contract/smoke.py`, asks a deployed service two paid chats under a spend cap, charging each the `cost_usd` its response reports, and asked no chat after one whose cost went unreported. Serving `full` puts the rewrite in every turn, and a rewrite its 1.0 s timeout cuts has an unknown cost (ADR 0029), up to one turn in nine by the laptop's distribution (ADR 0030), so that rule would fail a run whenever its first chat's rewrite was cut. On 2026-10-20 the project owner, philipstevens, ruled that the response keeps that cost null and that the cap, being a guard, may assume the worst and charge such a chat a ceiling instead (ADR 0031). The same day the owner chose the ceiling's basis, and split the part that serves `full` in two, this the first.

## Options

Each call's input could be bounded by its model's context window, which the provider enforces, or by the longest prompt the current index can build, which is tighter but goes stale at every reingest; the owner chose the first, since a budget guard with a stale bound is worse than a loose one. Judge calls could be counted by the citations the response lists or by the most claims generation's output could hold, since nothing caps a turn's claims. A chat that cannot be bounded could be charged a guess, or stop the run as an unreported chat did.

## Decision

**Ceiling.** `ceiling(meta, answer)` charges a chat whose cost went unreported the most its calls could bill at the service's listed prices, `PRICES`, `EMBEDDING_PRICES` and `RERANKER_PRICES`. Each completion reads its model's whole context window and writes its output limit: generation twice, `ATTEMPTS`, at 4,096 tokens; a judge call for each citation the answer lists, at 64; and under `full` the rewrite, at 1,024. The query's embedding reads one text a whole window long, four under `full`, with its three sub-queries; when `/v1/meta` lists a reranker, the rerank reads 50 candidates a whole window each. It counts only what `/v1/meta` names, so it fits the `hybrid` served now and `full` alike: for a chat with two citations it comes to $0.25479168 under `hybrid` and $0.29243392 under `full`. A chat with no answer, a `/v1/meta` that failed its check, or a model with no window on record has no bound, and the run stops.

**Windows.** `CONTEXT_TOKENS` holds 131,072 tokens for `openai/gpt-oss-120b` and for `qwen/qwen3.8-27b`, as each model's page on Groq, `console.groq.com/docs/model/<id>`, and its models table gave them, read between 17:12 and 17:15 UTC on 2026-10-20. It holds 32,768 for `Qwen/Qwen3-Embedding-0.6B` and `Qwen/Qwen3-Reranker-0.6B`, the `max_tokens` of DeepInfra's public model records, read at 17:12 UTC; DeepInfra's model pages agree, the reranker's stating "Context Length: 32k" and the embedding model's giving 32K as the 0.6B model's sequence length. The owner asked that `qwen/qwen3.8-27b`, which did not look like a real id, be resolved rather than matched to a near one: Groq's page for that exact id exists, and its table lists the model among its Preview models, "intended for evaluation purposes only".

**Size.** This part came to 128 changed lines, under CLAUDE.md's limit of about 400, against about 240 projected: 107 in the smoke test and its tests and 21 in this ADR. Its tests hold whichever pipeline the service serves, so the next part need not change them.

**Superseded in part.** ADR 0045 supersedes **Ceiling**: the smoke charges each chat the `charged_usd` its response reports, what the service's daily cap charged it, with no ceiling of its own. `CONTEXT_TOKENS` moved into `app/budget.py` with the readings above, and the cap counts each input at the smaller of its bytes and its model's window. A reply makes at most 16 claims.

## Consequences

A run asks its second chat after an unreported first only if the cap admits twice that chat's ceiling, $0.50958336 for two citations under `hybrid` and $0.58486784 under `full`, so `CAP_USD` must be set to match; the dearest chat so far still stands in for the next, as before. A model the service is changed to run needs its window here, read from its provider's page, or an unreported chat on it stops the run. Groq says a Preview model may be discontinued at short notice, so the judge's entry can outlive the model it names. The next part serves `full`, which this ceiling already counts.
