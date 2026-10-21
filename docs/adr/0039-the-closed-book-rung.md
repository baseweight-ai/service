# 0039. The closed_book rung

## Context

§8.10's `closed_book` rung retrieves nothing, and the generator answers from its parameters alone. The served prompt tells the model to decline unless the passages support an answer, "even if you know the answer from elsewhere" (ADR 0034), so with no passages it is told to decline, and would answer as the served system does rather than as the rung the ladder defines. On 2026-10-20 the project owner, philipstevens, chose a prompt of its own for it, approving `app/prompts/closed_book.txt` and a change to `app/generation.py` for it, outside the comparison task's files, and had the rung added to `/v1/compare` after the endpoint (ADR 0037) and its smoke coverage (ADR 0038). ADR 0037 set the comparison's limit at 8 an hour from three rungs, so a fourth changes it.

## Options

The rung could run the served prompt with no passages, which declines, or a prompt of its own. Its reply could keep the answer's schema, with its claims left empty, or have a schema of its own with no claims, which a second check would have to read. It could be verified, though it cites nothing to judge, or not.

## Decision

**The prompt.** `closed_book.txt` has the model answer from what it knows, say so in one sentence when it does not know, and leave its claims empty, since no passage comes with the question. It is followed by the answer's schema, as the served prompt is, and the user message is the question as the served one sends it, with no passage after it. A claim can cite no passage, so it names an unknown source, and the reply is retried and then fails, as any reply binding an unknown source does. Its version is the digest of its system message, which the `generate` span records under the name `closed_book`. This prompt is the eval's `closed_book` too: the harness, when built, generates that rung with it, so the rung the site shows is the rung measured.

**Generation.** `generate` takes a prompt, the served one unless given, and the daily cap bounds `closed_book`'s generation by its own request, as it bounds the served one's (ADR 0035).

**The rung.** First in ladder order. It generates and does nothing else: no search, so no passage titles, and no citation, so no verification. Its usage is its generation's. On 2026-10-20 its `compare.rung` span held `generate` alone in question 1's comparison, trace `302ecac66643361339d7f1a831fdd8fe` in the local Langfuse: 29 observations under one trace id, each other rung's stages under its own span.

**The limit.** The first five committed questions were each asked as a chat and as a comparison of four rungs, from the laptop with the compose stack up. `closed_book` answered all five from what the model knew and declined none, for $0.00022905 to $0.00089115 in 639 to 5,068 ms. On the fifth, `full`'s cost went unreported, as a rewrite its timeout cuts leaves it, so four pairs were counted: the chats cost a mean of $0.00175760 and the comparisons $0.00463359, 2.64 times a chat, and 20 × 0.00175760 / 0.00463359 = 7.586. `COMPARISONS_PER_HOUR` is therefore 7. The ten requests cost $0.03186962 as reported.

**The smoke run.** Four runs of `make smoke` then failed before their comparison, each on its first chat's retrieval at DeepInfra: twice the query embedding outlasted its 5.0 s timeout, once the rerank timed out in its TLS handshake, and once DeepInfra answered the rerank with an error status. Each failed the turn as `internal`, as §5 rules for both calls, and the smoke stopped as it should. Three direct rerank calls of question 1's 50 candidates then got 429, `{"detail":"Model busy, retry later"}`, within 180 ms each, the overload ADR 0022 recorded, while five query embeddings answered in 289 to 512 ms. Run again about ten minutes later, from 06:39 UTC, with nothing changed, `make smoke` passed every check: the chats cost $0.00115029 and $0.00183211, and the comparison $0.00383945 in 2,367 ms, its `closed_book`, `bm25`, `hybrid` and `full` rungs $0.0004149, $0.00108965, $0.00111401 and $0.00122089, $0.00682185 in all against the $0.05 cap.

**What is published.** `openapi.json`'s `Rung` name gains the value `closed_book`, a change to allowed values that the owner's approval of `/v1/compare`, which named all four rungs, covers; §6 and §7 name the rung.

**Size.** 260 changed lines, under CLAUDE.md's limit of about 400: 120 in code and the prompt, 99 in tests and 41 in this ADR, ADR 0037's note and §6 and §7, beside the generated `openapi.json`.

## Consequences

A client may start 7 comparisons an hour, derived again on the deployment. `closed_book`'s answer cites nothing, so the site presents it, as §6 has any uncited answer presented, as one no passage supports; whether its five answers were right was not checked, since the committed question set holds no answers, and how much the model answers from memory is the closed-book gap the eval measures and §8.9's `limitations` states. The smoke counts four rungs before it asks a comparison, at the dearest chat each. A smoke run fails whenever DeepInfra is overloaded, as it should, since the served path would fail the same turns. A rerank DeepInfra refuses with 429 reaches the client as `500` `internal`, not `rate_limited`, which ADR 0033 leaves to the API to map.
