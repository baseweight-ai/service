# 0025. Every query in one request

## Context

`docs/DESIGN.md` §5 runs the original query and the rewrite's sub-queries together: each query's dense list and BM25 list, each up to 50 deep, enters one fusion as a list of its own, 2 to 8 lists in all, and the reranker scores the fused candidates against the original query. ADR 0017's obligation for this work embeds every query in one request before any connection opens, and §7's tree has one `embed` span for every query and each arm running once per query with `rag.query.index`. The project owner, philipstevens, split the fan-out into three parts on 2026-10-19. This first one puts every query into one embedding request and runs every query's arms on the one connection retrieval opens. The second gives each query a connection of its own on one snapshot, the extra connections taking ACCESS SHARE with NOWAIT, and the third runs each query's arms in a thread of its own. Nothing serves a sub-query until the rewrite is served: the API still retrieves the one query.

## Options

The one request could be a public method of the embedder beside `query`, or retrieval calling the embedder's private `_embedded`. The query's index could reach each arm's span as a parameter of the arm, or be set by the caller around the arm, which cannot reach a span the arm opens itself. The statistics could be read once, after the lock and before any arm, or between the first query's two arms, where the one-query path read them until now.

## Decision

**One request.** `Embedder.queries` sends every query behind the model's query prompt in one request, waits the query's 5.0 s timeout, and returns the vectors in the order of the queries. Retrieval's `_vectors` makes that one call inside the `embed` span, before any connection opens, and `Embeds`, the embedder the API's stages hold, names `queries` in place of `query`. `hybrid` and `retrieve` take `sub_queries`, none by default, so `hybrid` with none is still the eval's `hybrid` rung and the API's served path.

**Each query's arms.** Inside the one transaction the statistics are read once, after the lock and before any arm, and each query in turn runs its dense arm on its own vector and its BM25 arm on its own text against them. Each arm's span carries `rag.query.index`, 0 for the original and then each sub-query in its order. Every list, each query's dense list and then its BM25 list, enters the one fusion unmerged, and `retrieve` reranks the fused candidates against the original query alone.

**Statements.** On 2026-10-19 libpq's protocol trace of retrievals over the ingest fixture, with the statistics cached, counted ten statements on the one connection for one query, as before, the statistics key now ahead of the dense arm, and twenty for three. Each sub-query adds five, its savepoint, `set_config`, dense arm, release and BM25 arm, run after the others on the same connection until the next part gives it a connection of its own.

**The reingest test.** It started its reingest from the statistics callable, which ran between the two arms. With the statistics read before any arm, the hook moved into the BM25 arm, so the test still starts a reingest between the arms and checks that it waits for retrieval to finish.

**Size.** This part came to 241 changed lines, under CLAUDE.md's limit of about 400, against 240 projected at the ratio part 1 measured: 75 in code, 141 in tests and 25 in this ADR.

## Consequences

An arm a test injects takes `query_index`. One embedding call carries every query, so its failure fails them all, as §5 has a failed embedding call fail the turn. The `embed` span gains its input tokens and cost in part 5a. The three paid real-query tests, which call `hybrid` with no sub-query, passed on 2026-10-19 against loopback fakes of Groq and DeepInfra with no provider key in the process, which shows that their code runs, not that the providers answer it.
