# 0060. A fake clock moved by the work, spans caught from the modules named, and the export's delay restored

## Context

The task's seventh part holds three tests that measure nothing, as the project owner, philipstevens, set it on 2026-10-26, with `tests/` added to its paths. `latency_ms` is a contract field, but the fake stages' clock stepped 0.25 s on every read, so any two reads gave 250 ms: a chat always reported 250, and with `started` moved in `turn()` to just before the response is built, all 16 tests in `tests/contract/test_chat.py` still passed on 2026-10-26, while a real chat would report 0. `capture()` swapped retrieval's tracer as well as those of the modules it was given, so the rewrite's span tests no longer checked that `query.rewrite` opens on the rewrite's own tracer: with the rewrite opening it on retrieval's, all 41 of its tests that `make test` runs passed. And the OTLP exporter's timeout test had its fake endpoint's delay cut from the 0.5 s that commit `d1a1532` gave it to 0.2 s, so an `EXPORT_TIMEOUT_S` anywhere in [0.2, 0.5) passed it, as 0.3 s did.

## Options

The fake clock could keep stepping on each read, which measures reads and not work; sleep in each fake stage and read real time, which is slow and varies from run to run; or be moved by each stage by a time of its own and read without moving, so that a latency is the sum of the stages run between its two reads. `capture()` could keep swapping retrieval's tracer, leaving callers unable to check which tracer a span opens on, or swap only the modules it is given. The delay is a value to restore.

## Decision

**The clock follows the work.** `Service` in `tests/contract/fakes.py` gives each fake stage a time of its own, each exact in binary: the rewrite 0.125 s, retrieval 0.5, the BM25 search 0.25, the fused search 0.375, generation 1.0, a closed-book answer 0.75 and judging 0.25. The clock reads where the stages have moved it and never moves on a read. A comparison's rungs run their stages at once, so the clock moves under a lock and never runs backwards. A chat now reports 1,875 ms, the 0.125 + 0.5 + 1.0 + 0.25 s of its stages; the assertion that expected 250 now expects that, and a new test checks it and that a generation two seconds slower makes the turn 3,875 ms.

**Only the modules named.** `capture()` swaps the tracers of the modules it is given, and retrieval's only when it is given none. The six calls that pass modules, for verification, the API and the rewrite, still pass, since none counted on retrieval's spans.

**The delay restored.** The fake endpoint answers an export half a second after reading it, as `d1a1532` had it.

**Accepted.** Every other finding of that review was a cleanup, most predating the change it reviewed, and the owner recorded each as accepted: a shadowed client local, a hand-built `Generation`, `CORS_ORIGINS` left to callers, `queued()`'s callable, `SPLIT` kept decoded, one chat post bypassing `posted()`, the shared fixture not using `sharing()`, a rewrite reply built three times, the contract fakes importing model ids from a unit-test module, and a duplicated `QUERY`.

**Tests.** The new latency test, written first, failed on the old clock, which gave 250 where it expected 1,875. In copies of the tree, each change was run against code that breaks what it guards. With `started` read after the stages, `turn()` reported 0 and both latency assertions failed, where the tests before this part passed all 16. With the rewrite opening its span on retrieval's tracer, 8 of its tests failed under the new `capture()`, where the old one passed all 41. With `EXPORT_TIMEOUT_S` at 0.3 s, the timeout test failed at the 0.5 s delay, and passed at 0.2. Then `make test` passed, 796 tests, and passed again in a network namespace holding only loopback; the `db` suite passed 83, and lint passed.

## Consequences

A fake stage added to `Service` needs a time in `took`, or running it raises `KeyError`. A comparison's rungs share the clock, so a rung's latency also counts the stages other rungs ran meanwhile; only the comparison's whole latency, the sum of every rung's stages, is fixed. A caller of `capture()` that wants retrieval's spans beside another module's must name retrieval. The timeout test takes 0.3 s longer. This part came to 89 changed lines, under CLAUDE.md's limit of about 400: 64 in tests and 25 in this ADR.
