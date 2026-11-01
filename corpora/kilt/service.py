"""Run as `uvicorn --factory corpora.kilt.service:create`."""

from urllib.parse import quote

from fastapi import FastAPI

from app.api import launched

from .pipeline import embedder

CORPUS = "kilt-wikipedia"

# Each citation's link to its article credits the article's authors, so the notice says only that
# the passages were changed, where they come from, and the licence with its URI.
ATTRIBUTION = (
    "Modified passages from Wikipedia articles, under CC BY-SA 3.0:"
    " https://creativecommons.org/licenses/by-sa/3.0/"
)
ARTICLE = "https://en.wikipedia.org/wiki/"
UNESCAPED = ";@$!*(),/~:"


def page_url(source_doc_id: str, title: str) -> str:
    """The English Wikipedia article titled `title`, as Wikipedia writes its URL."""
    return ARTICLE + quote(title.replace(" ", "_"), safe=UNESCAPED)


def create() -> FastAPI:
    """The API over the real stages, embedding queries as the KILT pipeline embeds the index."""
    return launched(CORPUS, ATTRIBUTION, page_url, embedder)
