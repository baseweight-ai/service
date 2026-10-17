"""The API served over the KILT index: its embedder, and what it says of the corpus.

Run as `uvicorn --factory corpora.kilt.service:create`.
"""

from functools import partial
from urllib.parse import quote

from fastapi import FastAPI

from app.api import configured, create_app, live, revision

from .pipeline import EMBEDDING_MODEL, EMBEDDING_REVISION

CORPUS = "kilt-wikipedia"

ATTRIBUTION = (
    "Passages are excerpts from English Wikipedia articles by Wikipedia contributors, as of the"
    " 2019-08-01 dump in the KILT knowledge source, split into chunks with wiki markup removed."
    " They are licensed under CC BY-SA 3.0: https://creativecommons.org/licenses/by-sa/3.0/."
    " Each citation links to its article."
)
ARTICLE = "https://en.wikipedia.org/wiki/"
UNESCAPED = ";@$!*(),/~:"


def page_url(source_doc_id: str, title: str) -> str:
    """The English Wikipedia article titled `title`, as Wikipedia writes its URL."""
    return ARTICLE + quote(title.replace(" ", "_"), safe=UNESCAPED)


def create() -> FastAPI:
    """The API over the real stages and the embedder that sized the chunks, about 3 GB loaded."""
    from ingest.embed import Embedder

    settings = configured(CORPUS, ATTRIBUTION, page_url, revision())
    return create_app(settings, live(partial(Embedder, EMBEDDING_MODEL, EMBEDDING_REVISION)))
