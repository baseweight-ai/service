# 0038. The smoke test's comparison

## Context

ADR 0015 has `make smoke` exercise every route of the running app, and ADR 0037 added `POST /v1/compare` without adding it there, leaving that claim false. On 2026-10-20 the project owner, philipstevens, had the coverage added before the `closed_book` rung, since a false claim in the repository is worse than a missing test. The smoke charges a chat whose cost went unreported the most it could have cost (ADR 0032), and asks nothing once the dearest chat so far could take the spend past its cap.

## Options

The comparison could be asked once or for each question. Before it is asked, the dearest chat so far could stand in for the whole comparison, or for each of its rungs. A rung that answers with its error inside a valid response could pass, since the body is the contract's, or fail the run. A failed rung, whose response lists no citations, could be charged nothing, a ceiling counted without its judge calls, or no bound at all.

## Decision

**What is asked.** After the two chats, one comparison of the first question, its body checked against the contract's `CompareResponse`. It is asked only while the spend so far, with the dearest chat so far standing in for each rung the contract names, stays within the cap; the rungs are read from the contract's `Rung` model, so a rung added there counts without an edit here. A comparison not asked fails the run, as a chat not asked does, and so does a rung that answered with an error.

**What it is charged.** Rung by rung: what each reported, or else `rung_ceiling`, the most its calls could bill on ADR 0032's basis. `full` is a chat's pipeline and is bounded as one; `hybrid` is answering, generation's two attempts and a judge call a citation, with one query's embedding; `bm25` is answering alone, since its search calls nothing. A failed rung lists no citations to count its judge calls by, so it has no bound. `tests/contract/test_smoke.py` works the three ceilings by hand for two citations: $0.254464, $0.25479168 and $0.29243392.

**The run.** On 2026-10-20, `make smoke` with its defaults, against `make serve` beside the compose stack, passed every check. The chats cost $0.00142947 and $0.00173419, and the comparison $0.00354735, its `bm25`, `hybrid` and `full` rungs $0.00105745, $0.00109461 and $0.00139529, in 3,374 ms; $0.00671101 in all against the $0.05 cap, every cost reported.

**Size.** 173 changed lines, under CLAUDE.md's limit of about 400: 148 in the smoke test and its tests, and 25 in this ADR and the note in ADR 0037.

**Superseded in part.** ADR 0045 supersedes **What it is charged**: a comparison is charged the sum of the `charged_usd` its rungs report, what the daily cap charged each, a failed rung's included, and `rung_ceiling` is gone. `SMOKE_CAP_USD`'s default is $10.25.

## Consequences

`make smoke` exercises every route again. At its default cap of $0.05 the comparison is asked only while both chats reported their costs: a chat charged its ceiling, as one whose rewrite its timeout cut is, leaves no room for it, and the run fails, as ADR 0034 records of the second chat. A rung added to the contract whose calls are more than answering, or other than it, needs its own case in `rung_ceiling`; `closed_book`, which generates and cites nothing, is answering with no judge call, which the default case already counts.
