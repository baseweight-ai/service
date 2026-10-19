# 0019. numpy, declared

## Context

The service imports numpy at runtime and never declared it. `ingest/embed.py` builds, checks and scales every vector a provider returns with it, `app/retrieval.py` imports that module for every turn, and `app/api.py` uses it for the startup probe's cosine. numpy reaches the environment only through `sentence-transformers`: on 2026-10-18 `uv tree --invert --package numpy` showed it required by that package, by `transformers` beneath it, and by `scikit-learn` and `scipy`, which it also pulls in, and by nothing the project declares itself. ADR 0017 obliges the next task to remove `sentence-transformers` and `torch` from `pyproject.toml` and `uv.lock`, which would take numpy with them, and the service would discover that only when it failed to import. CLAUDE.md asks an ADR of any new runtime dependency.

## Options

Leave numpy where it is, for the removal task to find. Rewrite the client's checks and scaling and the probe's cosine without it, as loops over lists. Or declare it now, at the version already in use.

## Decision

`pyproject.toml` declares `numpy==2.5.4`, the version `uv.lock` already resolved, pinned exactly as the project owner asked on 2026-10-18. That day PyPI listed 2.5.4 as numpy's latest release, published on 2026-10-10, not yanked, and requiring Python 3.12 or later, which the project requires too. The dependency is not new in practice: the service has used numpy all along through another package, at this same version. Declaring it is what makes removing that package safe. Rewriting the vector code by hand was rejected: it would replace a handful of array operations with loops written for no gain but the removal of a library the code was already built on.

## Consequences

`uv lock` changed two lines, numpy's entry among the project's own dependencies and its specifier, and no resolved version. The task that removes `sentence-transformers` and `torch` keeps numpy, and `uv tree` should then show it required by the project alone. A later numpy upgrade is a deliberate edit of `pyproject.toml` and the lock together.
