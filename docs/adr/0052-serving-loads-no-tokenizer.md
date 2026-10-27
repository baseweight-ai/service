# 0052. Serving loads no tokenizer

## Context

`ingest/run_ingest.py` imported `tokenizers` at the top of the module, for `pretrained`, which only the ingest step calls. The served API imports that module and never tokenizes: `app/retrieval.py` reads `TEXT_SEARCH_CONFIG` from it, `ingest/build_index.py` imports it, and so does `corpora/kilt/pipeline.py`, which `corpora/kilt/service.py` imports for `embedder`. Every process `make serve` started therefore loaded the library without calling it. A review of `ingest/` and `corpora/` on 2026-10-24 found this. Nothing would have caught the import coming back: the checks in `tests/unit/test_boundaries.py` read which way the source's imports run, not what a process loads.

## Options

The import could stay at the top, keeping one import style in `ingest/`, while every served process loads a library it never calls. It could move inside `pretrained`, so the served path never loads it, at the cost of a function-level import, of the kind `app/telemetry.py` already makes for the OTLP exporter, and of a missing library failing when `pretrained` is called rather than at import. `pretrained` could move to a module of its own, but `corpora/kilt/pipeline.py`, which the service imports, would import that module, so the function-level import would only move there. The rule could then be held by review, which lets a top-level import come back unnoticed; by a static check like the boundary checks, which must follow the import graph and misses a library that imports `tokenizers` itself; or by importing the served module in a fresh interpreter and reading `sys.modules`, which sees what loads by any route, at the cost of starting a process in `make test`.

## Decision

**Imported where used.** `pretrained` imports `tokenizers` when it is called, with a comment saying why. On 2026-10-24, importing `corpora.kilt.service` left the process with 71,932–72,036 kB resident before the change and 67,936–68,084 kB after, over five alternated runs of each, so between 3,848 and 4,100 kB less. The import itself took 657–799 ms before and 636–814 ms after, so any time saved lies inside the spread between runs.

**Guarded in a fresh interpreter.** `test_importing_the_served_api_loads_no_tokenizer`, in `tests/unit/test_boundaries.py` beside the import checks, imports `corpora.kilt.service`, the module `make serve` hands to uvicorn, and fails if any `tokenizers` module is in `sys.modules`. It runs the import in an interpreter of its own, since the test process has already imported whatever the other tests needed. Against an export of 56d7ee8, which has the top-level import, it failed with 14 `tokenizers` modules loaded; on this change it passed in 0.89 s, and under strace the import made no socket call. It runs in `make test`. Decided by the project owner, philipstevens, on 2026-10-24.

## Consequences

Nothing `corpora/kilt/service.py` imports, `app/` and `ingest/` included, may load `tokenizers` on import, by its own import statement or through a library's; a served feature that needs a tokenizer changes the test, with the ADR that records why. The test names `corpora.kilt.service`, so a second corpus's service goes unchecked until the test names it too, one more edit outside its package than ADR 0006 counts. It checks `tokenizers` alone; whatever else the served path loads without calling it goes unchecked. ADR 0006's account of `tests/unit/test_boundaries.py` lists checks that read the source, and this one runs the import. With the cleanup it came from and the correction to ADR 0006's test command, this part came to 84 changed lines, under CLAUDE.md's limit of about 400: 53 in code, 10 in tests, 2 in ADR 0006 and 19 in this ADR.
