"""The ratio's unit is a citation, one chunk cited for one claim; uncited text is in neither count.

A claim binds by containment, which cannot tell whether the answer asserts it, so each citation
keeps its span for a judge to read.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

WORD = re.compile(r"\w")


@dataclass(frozen=True)
class Citation[S]:
    marker: str
    claim: str
    source: S
    start: int
    end: int


@dataclass(frozen=True)
class Bound[S]:
    citations: tuple[Citation[S], ...]
    uncited: tuple[str, ...]
    unmatched: tuple[str, ...]
    unknown: tuple[str, ...]

    def supported_ratio(self, supported: Sequence[bool]) -> float | None:
        if len(supported) != len(self.citations):
            raise ValueError(f"{len(supported)} verdicts for {len(self.citations)} citations")
        return sum(supported) / len(supported) if self.citations else None


def labelled[S](chunks: Sequence[S]) -> dict[str, S]:
    return {f"c{i}": chunk for i, chunk in enumerate(chunks, 1)}


def bind[S](answer: str, claims: Iterable[tuple[str, str]], sources: Mapping[str, S]) -> Bound[S]:
    citations: list[Citation[S]] = []
    unmatched: list[str] = []
    unknown: list[str] = []
    seen: set[tuple[str, str]] = set()
    for claim, label in claims:
        start = answer.find(claim) if WORD.search(claim) else -1
        if start < 0:
            unmatched.append(claim)
        if label not in sources:
            unknown.append(label)
        if start >= 0 and label in sources and (claim, label) not in seen:
            seen.add((claim, label))
            citations.append(Citation(label, claim, sources[label], start, start + len(claim)))
    return Bound(tuple(citations), _uncovered(answer, citations), tuple(unmatched), tuple(unknown))


def _uncovered(answer: str, citations: Sequence[Citation]) -> tuple[str, ...]:
    stretches, covered = [], 0
    for start, end in sorted((citation.start, citation.end) for citation in citations):
        stretches.append(answer[covered:start])
        covered = max(covered, end)
    stretches.append(answer[covered:])
    return tuple(stretch.strip() for stretch in stretches if WORD.search(stretch))
