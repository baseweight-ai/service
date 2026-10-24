"""Embed documents and queries through a hosted, OpenAI-compatible embeddings endpoint.

A document is sent as written and a query behind the model's query prompt. Every vector is scaled
to unit length here, so what is stored does not depend on whether the provider normalises.
"""

import http.client
import ipaddress
import json
import tomllib
import traceback
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from itertools import batched
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

DIMENSIONS = 1_024
BATCH_TEXTS = 128
QUERY_TIMEOUT_S = 5.0
DOCUMENTS_TIMEOUT_S = 60.0
# The most bytes one number of a reply is read as: the shortest text that reads back as a double
# runs to about 25 characters, and the rest leaves room for its comma and a pretty printer's indent.
NUMBER_BYTES = 64
# An allowance for the rest of a reply, its ids, model and usage, which no count of numbers bounds.
# Both are judgements, not measurements.
REPLY_ALLOWANCE = 65_536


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

    http.client quotes a header value it refuses, and a key is one, so an error raised inside its
    putheader is replaced by a plain one, outside any handler, with nothing chained to it. Any other
    ValueError, such as one for a URL it cannot encode, is no header's and goes on as itself.
    """
    try:
        return opener.open(request, timeout=timeout)
    except ValueError as error:
        if not _from_putheader(error):
            raise
    raise ValueError(f"{request.full_url} was not called: HTTP refused a value it may not show")


def _from_putheader(error: ValueError) -> bool:
    """Whether `error` was raised inside http.client's putheader, where it refuses header values."""
    putheader = http.client.HTTPConnection.putheader.__code__
    return any(frame.f_code is putheader for frame, _ in traceback.walk_tb(error.__traceback__))


def secured(variable: str, url: str) -> str:
    """`url`, refused unless it is https or plain http to a loopback address reached directly.

    Any other scheme would carry the key beside it in cleartext, so `variable` is refused, naming
    its scheme, before a client exists to build a request.
    """
    try:
        parts = urlsplit(url)
        scheme, host = parts.scheme, parts.hostname
    except ValueError:
        # A host that does not parse leaves the scheme readable but cannot be shown to be loopback.
        scheme, host = url.partition(":")[0].lower(), None
    if scheme == "https" or (scheme == "http" and _direct_loopback(host)):
        return url
    shown = f"{scheme}://" if scheme else "no scheme"
    raise RuntimeError(
        f"{variable} uses {shown}, not https://; plain http is accepted only for a loopback"
        " address written as an IP, such as http://127.0.0.1:<port>, and reached without a proxy;"
        " see .env.example"
    )


def _direct_loopback(host: str | None) -> bool:
    """Whether `host` is a loopback address, written as one, that urllib reaches without a proxy.

    Only then does plain http stay on the machine: a name resolves wherever the resolver sends it,
    and urllib hands a plain-http request, key and all, to the proxy the environment names.
    """
    try:
        loopback = ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False
    return loopback and (
        "http" not in urllib.request.getproxies() or bool(urllib.request.proxy_bypass(host))
    )


def floor(provider: str, model: str, floors: Path) -> float:
    """The probe's floor for `model` at `provider`, refused unless `floors` holds one in [0, 1].

    A table that is missing or does not parse refuses too, so it can never approve an embedder.
    """
    try:
        table = tomllib.loads(floors.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise RuntimeError(f"{floors} could not be read, so it approves no embedder") from error
    if not isinstance(models := table.get(provider), dict):
        raise RuntimeError(f"{floors} lists no probe floor for any model at {provider}")
    if (least := models.get(model)) is None:
        raise RuntimeError(f"{floors} lists {provider} but no probe floor for {model}")
    if not isinstance(least, float) or not 0 <= least <= 1:
        raise RuntimeError(f"{floors} holds no probe floor in [0, 1] for {model} at {provider}")
    return least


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


def read_within(response: http.client.HTTPResponse, most: int) -> bytes | None:
    """`response`'s whole body, or None as soon as it shows itself longer than `most` bytes.

    A longer length declared is refused unread, and a body with none is read only one byte past the
    bound; a body that breaks off before its declared length raises IncompleteRead.
    """
    if response.length is not None and response.length > most:
        return None
    raw = response.read(most + 1)
    if len(raw) > most:
        return None
    if response.length:
        raise http.client.IncompleteRead(raw, response.length)
    return raw


def _counted(usage: object) -> int | None:
    """The input tokens a reply's `usage` counts, or None unless it gives a whole number from 0."""
    tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    whole = isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0
    return tokens if whole else None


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

        `tokens` adds up what the provider counted for each request, so a request it did not count
        is refused: the build reports that total, and one with an unknown part would be a guess.
        """
        for batch in map(list, batched(range(len(texts)), BATCH_TEXTS)):
            vectors, tokens = self._embedded([texts[i] for i in batch], DOCUMENTS_TIMEOUT_S)
            if tokens is None:
                raise EmbeddingFailed(
                    f"{self.endpoint} gave no token count for a batch", refusal="uncounted"
                )
            self.tokens += tokens
            yield batch, vectors

    def document(self, text: str) -> tuple[np.ndarray, int | None]:
        """`text`'s unit vector as a document, from one request, and the tokens billed, or None."""
        vectors, tokens = self._embedded([text], DOCUMENTS_TIMEOUT_S)
        return vectors[0], tokens

    def query(self, text: str, timeout: float | None = None) -> np.ndarray:
        """The unit vector for `text` as a query, waiting `timeout` s or else QUERY_TIMEOUT_S."""
        wait = QUERY_TIMEOUT_S if timeout is None else timeout
        return self._embedded([self.query_prompt + text], wait)[0][0]

    def queries(self, texts: Sequence[str]) -> tuple[np.ndarray, int | None]:
        """Each query's unit vector, in order, from one request, and the tokens billed, or None."""
        return self._embedded([self.query_prompt + text for text in texts], QUERY_TIMEOUT_S)

    def _embedded(self, texts: list[str], timeout: float) -> tuple[np.ndarray, int | None]:
        """A unit vector for each of `texts`, in order, and the provider's token count, if any.

        The reply is read no further than its numbers can take, so a broken or hostile endpoint
        cannot have it read without end.
        """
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
        most = len(texts) * self.dimensions * NUMBER_BYTES + REPLY_ALLOWANCE
        with response:
            raw = read_within(response, most)
        if raw is None:
            raise EmbeddingFailed(
                f"{self.endpoint} answered more than {most:,} bytes", refusal="oversized"
            )
        reply = json.loads(raw)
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
        return (vectors / norms).astype(np.float32), _counted(reply.get("usage"))
