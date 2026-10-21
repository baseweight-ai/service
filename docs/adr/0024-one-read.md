# 0024. One read

## Context

ADR 0017's **One read** has each arm return chunk ids and scores alone, fusion run on those, and the chunks fusion keeps read in one statement, with their pages' titles, inside the turn's snapshot and before any connection closes. Until this change each arm returned every row's text and index version, and ADR 0023 left the fused pages' titles to a statement of their own inside retrieval's transaction, for this part to replace. It is the second of the five parts the project owner, philipstevens, split the retrieval task into on 2026-10-19, placed before the fan-out so that the fan-out is written against arms that return ids and scores. The owner asked that this decision say whether the prompt's chunks are read before the connections close or on a connection opened after the rerank, with the statement count for each.

## Options

The prompt's chunks could come from the read of every candidate before the connections close, or from a second read of the top 8 on a connection opened after the rerank. An arm could keep returning every column of its rows, or return ids and scores. A chunk whose page has no row in `documents` could be dropped from the read by an inner join, or kept with no title by a left join.

## Decision

**Before the close.** The reranker scores every candidate's text and runs only once the connections have closed, so all the candidates' texts must be read inside the snapshot whatever else is read, and the prompt's chunks are among them. One read therefore serves the reranker, the prompt, the citations and the verifier. On 2026-10-19 libpq's protocol trace of one retrieval of one query over the ingest fixture, with the statistics cached, counted ten statements on its one connection: BEGIN, the lock, the savepoint, `set_config`, the dense arm, the savepoint's release, the statistics key, BM25, the read and COMMIT, as many as before, the read standing where the titles' read stood. A second read on a connection opened after the rerank would make it eleven statements and two opens, the second open costing about six round trips plus Neon's fixed 82 ms by ADR 0017's fit, and it would read outside the snapshot the reranker scored, so a reingest committed in between could change or remove what the prompt receives. That alternative was not built, so its count is the measured ten plus its own statement, not a measurement.

**Ids and scores.** `dense` and `bm25` return `Scored`, a chunk's id and its score, and fusion takes and returns them; the dense statement selects the id alone and the BM25 statement no longer joins `chunks` for its columns. `read` turns the fused ranking into hits in its order and with its scores, each with its text, page, paragraph range, index version and page title, from one statement over `chunks` left-joined to `documents`. A page with no row there comes back with a title of None, which the turn refuses for a prompt chunk, rather than the chunk vanishing from the read. `hybrid` records the index version from the read's hits, and the read has no span of its own, so §7's tree is unchanged.

**What went.** `titles` and `TITLES` in `app/db.py` had no caller once the read carried the titles, and were removed with the one database test that checked them, as the project owner approved on 2026-10-19 for that removal only.

**Bytes.** How many bytes the read saves is not measured here, as ADR 0017 left it; the re-derivation of the latency budget on the deployment measures the database line with them.

**Size.** This part came to 207 changed lines, under CLAUDE.md's limit of about 400, against 214 projected at the ratio part 1 measured: 79 in code, 103 in tests and 25 in this ADR.

## Consequences

A test of an arm reads its chunks' pages by id, since the arm no longer returns them. The eval harness's `bm25` and `dense` rungs, which no generator sees, read only their chunks' pages and ranges (ADR 0017), from rows that are ids and scores. The three paid real-query tests, unchanged by this part, passed on 2026-10-19 against loopback fakes of Groq and DeepInfra with no provider key in the process, which shows that their code runs, not that the providers answer it.
