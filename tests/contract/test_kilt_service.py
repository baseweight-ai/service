from unittest.mock import create_autospec

import pytest

from corpora.kilt import pipeline, service
from corpora.kilt.service import page_url


@pytest.mark.parametrize(
    "title, url",
    [
        ("Larkmoor", "https://en.wikipedia.org/wiki/Larkmoor"),
        # A space is an underscore and & is %26; parentheses and slashes stay as Wikipedia has them.
        ("Marley & Me (film)", "https://en.wikipedia.org/wiki/Marley_%26_Me_(film)"),
        ("AC/DC", "https://en.wikipedia.org/wiki/AC/DC"),
        # ö is U+00F6, C3 B6 in UTF-8; ü is U+00FC, C3 BC.
        ("Mötley Crüe", "https://en.wikipedia.org/wiki/M%C3%B6tley_Cr%C3%BCe"),
        # ? (0x3F) and # (0x23) would end the path, so they are escaped.
        ("Why? #1", "https://en.wikipedia.org/wiki/Why%3F_%231"),
    ],
)
def test_a_citation_links_the_english_wikipedia_article_by_its_title(title, url):
    assert page_url("12345", title) == url


def test_the_attribution_marks_the_passages_modified_and_names_their_source_and_licence():
    # The site shows this string verbatim, so a change to it is one the site must copy.
    assert service.ATTRIBUTION == (
        "Modified passages from Wikipedia articles, under CC BY-SA 3.0:"
        " https://creativecommons.org/licenses/by-sa/3.0/"
    )


def test_the_service_embeds_queries_through_the_pipelines_hosted_embedder(monkeypatch):
    launched = create_autospec(service.launched)
    monkeypatch.setattr(service, "launched", launched)
    service.create()
    launched.assert_called_once_with(
        service.CORPUS, service.ATTRIBUTION, service.page_url, pipeline.embedder
    )
