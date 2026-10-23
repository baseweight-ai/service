# 0029. The rewrite call

## Context

`docs/DESIGN.md` §5 never retries a failed rewrite. A spend-limit refusal or a rate limit fails the turn at once, with the envelope generation would return. Any other failure leaves the turn on the original query alone, recorded on the rewrite's span: another provider error, a reply that breaks the schema or the limits, one cut short, or no reply within the rewrite's timeout. On 2026-10-19 the project owner, philipstevens, ruled that list complete, so anything else fails the turn as `internal`. The timeout is 1,250 ms provisionally; the owner set that it comes from what the fallback costs, which only the eval measures, and from the call's measured distribution until then. `OpenAICompatible` waited a fixed 60 s, and the owner approved changing `app/generation.py` so that a call can wait less. ADR 0022 records a cost that is not known as absent, never as zero. This is the second of the rewrite's three parts, as the owner split it on 2026-10-19; the span and the measured timeout come next, and nothing calls the stage until the rewrite is served.

## Options

The rewrite's timeout could be a parameter of each call on the generator's own object, or a second `OpenAICompatible` built with it, leaving two objects for one model where health and meta name each model by the object that runs it. It could bound each socket operation, as the embedder's and the reranker's timeouts do, or the whole call, by a thread whose abandoned call would run on. The two refusals could be told from other errors by the pattern the API already matches for the spend limit, moved where both modules can import it, or by a copy of it. A call that failed could count as costing nothing, as verification counts a provider's error, or as costing an unknown amount wherever nothing shows the provider billed nothing.

## Decision

**Timeout.** `OpenAICompatible`'s call takes `timeout_s`, which each socket operation waits, and waits generation's 60 s unless the caller sets one. `rewrite` calls the generator's own object with its `TIMEOUT_S`, 1.25 s, provisional until the next part measures the call. As with the embedder and the reranker, urllib applies it to each connect and each read rather than to the whole call, so a call can outrun it by a handshake.

**One call.** `rewrite` sends `request_body` once. A `ProviderError` with status 429, or a 400 whose body holds `blocked_api_access`, is raised as it came, so the turn is answered as generation's refusal would be. `SPEND_LIMIT`, which matches that code, moved to `app/generation.py`, and `app/api.py` imports it from there. Any other `ProviderError` falls back: an error response, a timeout, a dropped connection, or whatever else the provider raised. So does a reply that is not a chat completion, has no content, is not the schema's object, breaks a cap, or stopped at the 1,024-token limit. A fallback has no sub-query and `fallback` set. Anything else raises, since a fault of the service's own is not one of the failures a turn survives.

**Cost.** A reply the provider gave is priced from its counts, as generation prices one. A whole error response billed nothing, so its cost is zero. A call that failed without one, such as a timeout or a dropped connection, may still have been answered and billed, so its counts and cost are unknown, None rather than zero. Generation and verification count any provider error as costing nothing, but they raise it, and no response reports that figure; a rewrite that fell back reports its cost into the turn's `cost_usd` once the rewrite is served.

**Paid smoke.** On 2026-10-19 `test_a_real_rewrite_is_answered_under_the_strict_schema` sent the committed set's first question to `openai/gpt-oss-120b` on Groq, waiting 60 s rather than 1.25 s, since it checks the schema rather than the latency. The reply was valid under the strict schema and held no sub-query, the question asking for one fact, and Groq counted 450 input and 83 output tokens, $0.0001173 at the listed prices. That shows the schema accepted and the checks passed, not that questions decompose, which the next part's measurement over many questions shows.

**Superseded in part.** ADR 0041 supersedes the test of the spend limit in **One call**: the rewrite reads it, as the API does, from the code a whole error response's error object names, whatever its status, and `SPEND_LIMIT` is that code, not a pattern matched in the message.

**Size.** This part came to 229 changed lines, under CLAUDE.md's limit of about 400, against 330 projected at the ratio part 1 measured: 70 in code, 134 in tests and 25 in this ADR.

## Consequences

The next part records the fallback and its cause on the `query.rewrite` span with `rag.query.*`, times this call, and sets the provisional timeout from its distribution; the final value waits for the eval to measure what falling back costs. Serving the rewrite maps nothing new: the refusals it raises are the `ProviderError`s the API already answers by status. The paid test makes one call each time it runs.
