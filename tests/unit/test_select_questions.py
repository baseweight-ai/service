import json
from collections import Counter

import pytest

from corpora.kilt.select import OUT, SEED, main, question, select


def cite(page, i):
    return {"wikipedia_id": str(page), "start_paragraph_id": i, "end_paragraph_id": i}


def row(kilt_id, cited=((7, 1),)):
    output = {"answer": "a", "provenance": [cite(page, paragraph) for page, paragraph in cited]}
    return {"id": kilt_id, "input": f"q{kilt_id}?", "output": [output]}


def pool():
    tasks = ("hotpotqa", "nq", "triviaqa")
    return [question(task, row(f"{task}{i}")) for task in tasks for i in range(300)]


def committed():
    with OUT.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_the_same_seed_selects_the_same_400_questions_twice():
    candidates = pool()
    first = select(candidates, SEED)
    assert len(first) == 400
    assert select(candidates[::-1], SEED) == first
    assert select(candidates, SEED + 1) != first


def test_no_selected_question_is_from_triviaqa():
    assert Counter(q["task"] for q in select(pool(), SEED)) == {"hotpotqa": 200, "nq": 200}
    questions = committed()
    assert Counter(q["task"] for q in questions) == {"hotpotqa": 200, "nq": 200}
    assert len({(q["task"], q["kilt_id"]) for q in questions}) == 400


def test_every_selected_question_has_a_provenance_page_and_paragraph_id():
    nq_like = {
        "id": "x",
        "input": "q?",
        "output": [
            {"answer": "a", "provenance": [cite(7, 3), cite(12, 0)]},
            {"answer": "b"},
            {"provenance": [cite(7, 1)]},
        ],
    }
    # Pages sort as numbers (7 before 12), paragraph ids merge across outputs: 7 -> {3} | {1}.
    assert question("nq", nq_like) == {
        "kilt_id": "x",
        "task": "nq",
        "question": "q?",
        "provenance": [
            {"page_id": "7", "paragraph_ids": [1, 3]},
            {"page_id": "12", "paragraph_ids": [0]},
        ],
    }
    assert question("nq", {"id": "u", "input": "q?", "output": [{"answer": "a"}]}) is None
    assert question("nq", row("e", cited=())) is None
    for q in committed():
        assert q["provenance"], q["kilt_id"]
        for page in q["provenance"]:
            assert page["page_id"].isdigit(), q["kilt_id"]
            assert page["paragraph_ids"], q["kilt_id"]
            assert all(isinstance(i, int) and i >= 0 for i in page["paragraph_ids"]), q["kilt_id"]


@pytest.mark.network
def test_the_selection_rewrites_the_committed_question_set_byte_for_byte(tmp_path):
    out = tmp_path / OUT.name
    main(out)
    assert out.read_bytes() == OUT.read_bytes()
