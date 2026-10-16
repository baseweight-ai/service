"""Bind an answer's claims to the chunks they cite, and find the answer text no claim covers.

The model returns its citations as data, not as markers in its prose: the answer text, and a list
of claims, each a passage copied verbatim from the answer with the source_id of the chunk that
supports it. The prompt labels its chunks c1, c2 and so on, and those labels are the source_ids.
A claim must hold a word and occur in the answer exactly as written; one that does not was
paraphrased or invented, and is unmatched. A source_id that names no chunk is unknown. Either makes
the output invalid, and neither binds. Exact containment is the only check, so nothing in how the
answer is punctuated, bracketed or laid out can change what it cites. Containment cannot tell
whether a claim means what the answer asserts: a passage cut from inside "it is false that the mill
closed" is contained. So each citation keeps where its claim sits, for a judge to read it in place.

A citation is one chunk cited for one claim, the unit support is judged on, and a claim repeated
with the same source_id makes one. Two chunks backing one claim make two citations, judged
separately. The supported ratio is supported citations over citations, so it measures whether what
an answer cites holds up, not how much of the answer is cited. Answer text that no claim covers is
reported as uncited, as written, and stays out of both counts: two supported citations beside three
uncited sentences give 2/2 = 1.0, not 2/5 = 0.4. An answer that cites nothing has no ratio, None
rather than 0 or 1, because either number would report an unmeasured answer as a measured one.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

WORD = re.compile(r"\w")


@dataclass(frozen=True)
class Citation[S]:
    """A chunk cited for a claim: its label, the claim, the chunk, and the claim's span."""

    marker: str
    claim: str
    source: S
    start: int
    end: int


@dataclass(frozen=True)
class Bound[S]:
    """An answer's citations, the text no claim covers, and the claims and labels binding none."""

    citations: tuple[Citation[S], ...]
    uncited: tuple[str, ...]
    unmatched: tuple[str, ...]
    unknown: tuple[str, ...]

    def supported_ratio(self, supported: Sequence[bool]) -> float | None:
        """Supported citations over citations, from one verdict per citation; None with none."""
        if len(supported) != len(self.citations):
            raise ValueError(f"{len(supported)} verdicts for {len(self.citations)} citations")
        return sum(supported) / len(supported) if self.citations else None


def labelled[S](chunks: Sequence[S]) -> dict[str, S]:
    """Each chunk under the source_id that names it: c1 for the first, c2 for the next."""
    return {f"c{i}": chunk for i, chunk in enumerate(chunks, 1)}


def bind[S](answer: str, claims: Iterable[tuple[str, str]], sources: Mapping[str, S]) -> Bound[S]:
    """Each claim and its source_id, bound to the source named and placed in `answer`.

    A claim that occurs more than once is placed at its first occurrence.
    """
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
    """The stretches of `answer` outside every claim's span that hold a word, space stripped."""
    stretches, covered = [], 0
    for start, end in sorted((citation.start, citation.end) for citation in citations):
        stretches.append(answer[covered:start])
        covered = max(covered, end)
    stretches.append(answer[covered:])
    return tuple(stretch.strip() for stretch in stretches if WORD.search(stretch))
