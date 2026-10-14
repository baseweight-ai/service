import json

import pytest

from corpora.kilt.parse import parse


def record(title, *text):
    page = {"_id": "7", "wikipedia_id": "7", "wikipedia_title": title, "text": list(text)}
    return json.dumps(page).encode()


@pytest.mark.parametrize(
    ("paragraph", "parsed"),
    [
        ("BULLET::::- Upper mill, built of flint.\n", "- Upper mill, built of flint.\n"),
        ("BULLET::::1. Upper mill, built of flint.\n", "1. Upper mill, built of flint.\n"),
        ("The upper mill is built of flint.\n", "The upper mill is built of flint.\n"),
    ],
)
def test_a_bullet_paragraph_loses_its_marker_and_any_other_is_unchanged(paragraph, parsed):
    page = parse(record("Mills", "Mills\n", paragraph))
    assert page["paragraphs"] == ["Mills\n", parsed]
    assert page["sections"] == set()


def test_a_paragraph_with_an_html_entity_parses_as_written():
    text = ["Blood &amp; Chrome\n", "Blood &amp; Chrome aired in 2012, rated &quot;TV-14&quot;.\n"]
    page = parse(record("Blood & Chrome", *text))
    assert page["title"] == "Blood & Chrome"
    assert page["paragraphs"] == text
