"""Embed documents and queries through a hosted, OpenAI-compatible embeddings endpoint.

A document is sent as written and a query behind the model's query prompt. Every vector is scaled
to unit length here, so what is stored does not depend on whether the provider normalises.
"""

import contextlib
import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from itertools import batched
from urllib.parse import urlsplit

import numpy as np

DIMENSIONS = 1_024
BATCH_TEXTS = 128
QUERY_TIMEOUT_S = 5.0
DOCUMENTS_TIMEOUT_S = 60.0


class EmbeddingFailed(RuntimeError):
    """The endpoint answered an error `status`, or a reply that failed the check `refusal` names."""

    def __init__(self, message: str, status: int | None = None, refusal: str | None = None):
        super().__init__(message)
        self.status, self.refusal = status, refusal


class Unredirected(urllib.request.HTTPRedirectHandler):
    """Follows no redirect, so the request and its key go only to the configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(Unredirected)


def send(
    opener: urllib.request.OpenerDirector, request: urllib.request.Request, timeout: float
) -> http.client.HTTPResponse:
    """`request`'s response through `opener`, or an error that holds none of its header values.

    http.client quotes a value it refuses, and a key is one, so that error is suppressed and a
    plain one raised in its place, outside any handler, with nothing chained to it.
    """
    with contextlib.suppress(ValueError):
        return opener.open(request, timeout=timeout)
    raise ValueError(f"{request.full_url} was not called: HTTP refused a value it may not show")


def error_detail(error: urllib.error.HTTPError) -> str:
    """The first 2,000 bytes of an error response's body, refused if the body broke off sooner.

    http.client returns a short read without failing, so a body cut off shows only here, and only
    a whole error response may lend a failure its status.
    """
    detail = error.read(2000)
    wanted = min(2000, int(error.headers.get("Content-Length", len(detail))))
    if len(detail) < wanted:
        raise http.client.IncompleteRead(detail, wanted - len(detail)) from error
    return detail.decode(errors="replace")


class Embedder:
    """`model` behind an OpenAI-compatible embeddings `endpoint`, asked for `dimensions` per vector.

    A model behind an API has no revision, so the endpoint's host names the provider instead.
    """

    def __init__(
        self, endpoint: str, model: str, query_prompt: str, key: str, dimensions: int = DIMENSIONS
    ):
        self.endpoint, self.model, self.query_prompt = endpoint, model, query_prompt
        self.provider, self.dimensions = urlsplit(endpoint).hostname, dimensions
        self.tokens = 0
        self._key = key

    def documents(self, texts: Sequence[str]) -> Iterator[tuple[list[int], np.ndarray]]:
        """Unit vectors for `texts` as documents, a request at a time, with the indices it holds.

        `tokens` adds up what the provider counted for each request.
        """
        for batch in map(list, batched(range(len(texts)), BATCH_TEXTS)):
            vectors, tokens = self._embedded([texts[i] for i in batch], DOCUMENTS_TIMEOUT_S)
            self.tokens += tokens
            yield batch, vectors

    def query(self, text: str, timeout: float | None = None) -> np.ndarray:
        """The unit vector for `text` as a query, waiting `timeout` s or else QUERY_TIMEOUT_S."""
        wait = QUERY_TIMEOUT_S if timeout is None else timeout
        return self._embedded([self.query_prompt + text], wait)[0][0]

    def _embedded(self, texts: list[str], timeout: float) -> tuple[np.ndarray, int]:
        """A unit vector for each of `texts`, in order, and the tokens the provider counted."""
        body = {
            "model": self.model,
            "input": texts,
            "dimensions": self.dimensions,
            "encoding_format": "float",
        }
        sent = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )
        try:
            response = send(OPENER, sent, timeout)
        except urllib.error.HTTPError as error:
            failure = f"{self.endpoint} answered {error.code}: {error_detail(error)}"
            raise EmbeddingFailed(failure, status=error.code) from error
        with response:
            reply = json.load(response)
        data = sorted(reply["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise EmbeddingFailed(
                f"{self.endpoint} did not answer each of its {len(texts)} inputs once",
                refusal="unmatched_inputs",
            )
        try:
            vectors = np.array([item["embedding"] for item in data], dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise EmbeddingFailed(
                f"{self.endpoint} answered vectors that are not numbers of one shape",
                refusal="wrong_shape",
            ) from error
        if vectors.shape != (len(texts), self.dimensions):
            raise EmbeddingFailed(
                f"{self.endpoint} answered vectors of shape {vectors.shape},"
                f" not {(len(texts), self.dimensions)}",
                refusal="wrong_shape",
            )
        # Checked before scaling, which would spread a NaN across every component of its vector.
        if not np.isfinite(vectors).all():
            raise EmbeddingFailed(
                f"{self.endpoint} answered a vector holding a value that is not a finite number",
                refusal="not_finite",
            )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not norms.all():
            raise EmbeddingFailed(
                f"{self.endpoint} answered a zero vector, which has no direction",
                refusal="zero_vector",
            )
        return (vectors / norms).astype(np.float32), reply["usage"]["prompt_tokens"]
