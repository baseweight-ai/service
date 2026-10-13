# Architecture decision records

[CLAUDE.md](../../CLAUDE.md) says when an ADR is required; this file sets the format.

File: `docs/adr/NNNN-slug.md`. `NNNN` is the next unused number, zero-padded to four digits
and starting at `0001`; `slug` is a short lowercase kebab-case title.

Content: four short sections, one per heading. The Decision section may hold one short paragraph per decision.

~~~markdown
# NNNN. Title

## Context
What forces a decision now, and the constraints on it.

## Options
The alternatives considered, each with its main trade-off.

## Decision
The option chosen, and why.

## Consequences
What later tasks must now do or avoid, and what becomes easier or harder.
~~~
