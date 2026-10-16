import numpy as np
import pytest

from app.citations import bind, labelled

SOURCES = labelled(["chunk 1", "chunk 2"])
FORD = "Larkmoor grew up around a ford."
MILL = "Its mill closed in 1901."
ANSWER = f"{FORD} {MILL}"


def cited(bound):
    """Each citation as its marker, its claim and the chunk it names."""
    return [(c.marker, c.claim, c.source) for c in bound.citations]


def test_chunks_are_labelled_c1_onwards_in_order():
    assert labelled(["first", "second", "third"]) == {"c1": "first", "c2": "second", "c3": "third"}


def test_each_claim_binds_to_the_chunk_its_source_id_names_where_it_occurs():
    bound = bind(ANSWER, [(FORD, "c1"), (MILL, "c2")], SOURCES)
    assert cited(bound) == [("c1", FORD, "chunk 1"), ("c2", MILL, "chunk 2")]
    # FORD is 31 characters, 8 + 4 + 2 + 6 + 1 + 5 letters and stops plus 5 spaces, so it spans
    # [0, 31). MILL starts after the space at 31 and is 24 long, 3 + 4 + 6 + 2 + 5 plus 4 spaces,
    # so it spans [32, 56).
    assert [(c.start, c.end) for c in bound.citations] == [(0, 31), (32, 56)]
    assert (bound.uncited, bound.unmatched, bound.unknown) == ((), (), ())


def test_a_claim_can_be_any_passage_of_the_answer_such_as_one_clause():
    answer = "Larkmoor grew up around a ford, and its mill closed in 1901."
    claims = [("Larkmoor grew up around a ford", "c1"), ("its mill closed in 1901", "c2")]
    bound = bind(answer, claims, SOURCES)
    assert cited(bound) == [
        ("c1", "Larkmoor grew up around a ford", "chunk 1"),
        ("c2", "its mill closed in 1901", "chunk 2"),
    ]


@pytest.mark.parametrize(
    "claim",
    [
        # A paraphrase, a change of case or punctuation, and something the answer never says.
        "Larkmoor developed around a ford.",
        "larkmoor grew up around a ford.",
        "Larkmoor grew up around a ford!",
        "The mill reopened in 1950.",
        # A claim with no word in it, which almost any answer contains.
        "",
        ".",
    ],
)
def test_a_claim_not_found_verbatim_in_the_answer_is_unmatched_and_cites_nothing(claim):
    bound = bind(ANSWER, [(claim, "c1")], SOURCES)
    assert bound.unmatched == (claim,)
    assert (bound.citations, bound.unknown) == ((), ())
    assert bound.uncited == (ANSWER,)


@pytest.mark.parametrize("label", ["c3", "c0", "C1", "1"])
def test_a_source_id_naming_no_chunk_is_unknown_and_cites_nothing(label):
    bound = bind(ANSWER, [(MILL, label)], SOURCES)
    assert bound.unknown == (label,)
    assert (bound.citations, bound.unmatched) == ((), ())
    assert bound.uncited == (ANSWER,)


def test_a_claim_can_be_unmatched_and_unknown_at_once():
    bound = bind(ANSWER, [("The mill reopened in 1950.", "c9")], SOURCES)
    assert (bound.unmatched, bound.unknown) == (("The mill reopened in 1950.",), ("c9",))


def test_a_claim_repeated_with_the_same_source_id_makes_one_citation():
    assert cited(bind(ANSWER, [(MILL, "c2"), (MILL, "c2")], SOURCES)) == [("c2", MILL, "chunk 2")]


def test_two_chunks_backing_one_claim_make_a_citation_each():
    bound = bind(ANSWER, [(MILL, "c2"), (MILL, "c1")], SOURCES)
    assert cited(bound) == [("c2", MILL, "chunk 2"), ("c1", MILL, "chunk 1")]


def test_a_claim_found_more_than_once_is_placed_at_its_first_occurrence():
    answer = "The ford was used in 1901. The mill closed. The ford was used in 1901."
    bound = bind(answer, [("The ford was used in 1901.", "c1")], SOURCES)
    # The claim is 26 characters, 3 + 4 + 3 + 4 + 2 + 5 letters and stops plus 5 spaces.
    assert [(c.start, c.end) for c in bound.citations] == [(0, 26)]
    assert bound.uncited == ("The mill closed. The ford was used in 1901.",)


@pytest.mark.parametrize(
    ("answer", "claims", "uncited"),
    [
        # Text between two claims is one stretch, however many sentences it holds.
        (
            f"{FORD} Nobody knows when. Few records survive. {MILL}",
            [(FORD, "c1"), (MILL, "c2")],
            ("Nobody knows when. Few records survive.",),
        ),
        # Text before the first claim and after the last is reported in the order it is written.
        (
            f"In short: {FORD} Nobody knows when.",
            [(FORD, "c1")],
            ("In short:", "Nobody knows when."),
        ),
        # A connective between claims is text no claim covers; punctuation alone is not reported.
        (
            "Larkmoor grew up around a ford, and its mill closed in 1901.",
            [("Larkmoor grew up around a ford", "c1"), ("its mill closed in 1901", "c2")],
            (", and",),
        ),
        (
            "Larkmoor grew up around a ford; its mill closed in 1901.",
            [("Larkmoor grew up around a ford", "c1"), ("its mill closed in 1901", "c2")],
            (),
        ),
        # Overlapping claims cover their union.
        (
            "Larkmoor grew up around a ford in 1200. Nobody knows when.",
            [("Larkmoor grew up around a ford", "c1"), ("a ford in 1200.", "c2")],
            ("Nobody knows when.",),
        ),
    ],
)
def test_uncited_is_the_answer_text_no_claim_covers(answer, claims, uncited):
    assert bind(answer, claims, SOURCES).uncited == uncited


def test_brackets_and_markers_in_the_answer_text_are_ordinary_text():
    answer = "Its configuration is [Rn] 5f14 [c3] (c1)."
    bound = bind(answer, [("Its configuration is [Rn] 5f14", "c1")], SOURCES)
    assert cited(bound) == [("c1", "Its configuration is [Rn] 5f14", "chunk 1")]
    assert (bound.unmatched, bound.unknown) == ((), ())
    assert bound.uncited == ("[c3] (c1).",)


@pytest.mark.parametrize(
    ("answer", "uncited"),
    [("The sources do not say.", ("The sources do not say.",)), ("", ()), (" \n ", ())],
)
def test_an_answer_with_no_claims_has_no_citations_and_no_ratio(answer, uncited):
    bound = bind(answer, [], SOURCES)
    assert bound.citations == ()
    assert bound.uncited == uncited
    assert bound.supported_ratio([]) is None


def test_the_ratio_counts_citations_so_uncited_text_stays_out_of_it():
    answer = f"{FORD} {MILL} Few records survive. The ford is still used. Visitors come in summer."
    bound = bind(answer, [(FORD, "c1"), (MILL, "c2")], SOURCES)
    assert len(bound.citations) == 2
    assert bound.uncited == (
        "Few records survive. The ford is still used. Visitors come in summer.",
    )
    # Two supported citations over two citations is 2/2 = 1.0. The three uncited sentences make no
    # citation, so they stay out of the denominator, where they would make it 2/5 = 0.4.
    assert bound.supported_ratio([True, True]) == 1.0
    # One of the two supported: 1/2 = 0.5.
    assert bound.supported_ratio([True, False]) == 0.5


def test_the_ratio_takes_one_verdict_per_citation():
    bound = bind(ANSWER, [(FORD, "c1")], SOURCES)
    with pytest.raises(ValueError):
        bound.supported_ratio([True, True])


def test_the_ratio_is_none_only_when_there_are_no_citations_whatever_holds_the_verdicts():
    # One citation judged unsupported is 0 supported over 1 citation, 0/1 = 0.0, though a
    # one-element array of False is falsy.
    assert bind(ANSWER, [(FORD, "c1")], SOURCES).supported_ratio(np.array([False])) == 0.0
    # No citations, so no verdicts and no ratio.
    assert bind(ANSWER, [], SOURCES).supported_ratio([]) is None
