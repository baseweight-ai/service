"""Vectors are scaled to unit length here, whether or not the provider normalises them."""

import email.message
import http.client
import ipaddress
import json
import math
import re
import tomllib
import traceback
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from itertools import batched
from pathlib import Path
from typing import Any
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
BLANK = b"[key]"
SECONDS = re.compile(r"[0-9]{1,9}(\.[0-9]+)?")


class EmbeddingFailed(RuntimeError):
    """`retry_after` is the seconds an error response asked the client to wait, if any."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        refusal: str | None = None,
        retry_after: int | None = None,
    ):
        super().__init__(message)
        self.status, self.refusal, self.retry_after = status, refusal, retry_after


class Unredirected(urllib.request.HTTPRedirectHandler):
    """Follows no redirect, so the request and its key go only to the configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(Unredirected)


def send(
    opener: urllib.request.OpenerDirector, request: urllib.request.Request, timeout: float
) -> http.client.HTTPResponse:
    """http.client quotes a header value it refuses, and a key is one, so its error is replaced.

    The replacement is raised outside any handler, with nothing chained; any other ValueError goes
    on as itself.
    """
    try:
        return opener.open(request, timeout=timeout)
    except ValueError as error:
        if not _from_putheader(error):
            raise
    raise ValueError(f"{request.full_url} was not called: HTTP refused a value it may not show")


def _from_putheader(error: ValueError) -> bool:
    putheader = http.client.HTTPConnection.putheader.__code__
    return any(frame.f_code is putheader for frame, _ in traceback.walk_tb(error.__traceback__))


def secured(variable: str, url: str) -> str:
    """Refuse `url` unless it is https, or plain http to a loopback address reached directly.

    Any other scheme carries the key in cleartext. A user name or password is refused too, since
    every error quoting the URL would show it.
    """
    try:
        parts = urlsplit(url)
        scheme, host, authority = parts.scheme, parts.hostname, parts.netloc
    except ValueError:
        # A host that does not parse leaves the scheme readable but cannot be shown to be loopback,
        # and where a user name would sit is unknown, so the whole URL is searched for one.
        scheme, host, authority = url.partition(":")[0].lower(), None, url
    if "@" in authority:
        raise RuntimeError(
            f"{variable} holds a user name or password, which errors that quote the URL would"
            " show; see .env.example"
        )
    if scheme == "https" or (scheme == "http" and _direct_loopback(host, url)):
        return url
    shown = f"{scheme}://" if scheme else "no scheme"
    raise RuntimeError(
        f"{variable} uses {shown}, not https://; plain http is accepted only for a loopback"
        " address written as an IP, such as http://127.0.0.1:<port>, and reached without a proxy;"
        " see .env.example"
    )


def _direct_loopback(host: str | None, url: str) -> bool:
    """Whether plain http to `host` stays on the machine: a loopback IP that no proxy takes.

    A name resolves wherever the resolver sends it, and urllib hands a plain-http request to the
    environment's proxy unless `no_proxy` exempts the host as urllib's own request holds it,
    brackets and port kept.
    """
    try:
        loopback = ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False
    return loopback and (
        "http" not in urllib.request.getproxies()
        or bool(urllib.request.proxy_bypass(urllib.request.Request(url).host))
    )


def floor(provider: str, model: str, floors: Path) -> float:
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


def blanked(body: bytes, key: str) -> bytes:
    """A provider can echo the key in an error body, which errors here quote, so it is blanked.

    A body read only so far can end inside an echoed key, so an end that begins the key is too.
    """
    secret = key.encode()
    if not secret:
        return body
    body = body.replace(secret, BLANK)
    for size in range(len(secret) - 1, 0, -1):
        if body.endswith(secret[:size]):
            return body[:-size] + BLANK
    return body


def delay(headers: email.message.Message) -> int | None:
    """The whole seconds an error response's Retry-After asks to wait, None if not in seconds."""
    value = (headers.get("Retry-After") or "").strip()
    return math.ceil(float(value)) if SECONDS.fullmatch(value) else None


def error_body(error: urllib.error.HTTPError, most: int, key: str) -> bytes:
    """Up to `most` bytes of an error response's body, its `key` blanked, refused if it broke off.

    A body cut off shows only in the length http.client still expects, as it parsed the declared
    one, or, if chunked, as its own IncompleteRead, raised again here blanked with nothing chained;
    only a whole error response may lend a failure its status.
    """
    try:
        body = error.read(most)
    except http.client.IncompleteRead as cut:
        partial = cut.partial
    else:
        if len(body) < most and (expected := getattr(error.fp, "length", None)):
            raise http.client.IncompleteRead(blanked(body, key), expected) from error
        return blanked(body, key)
    raise http.client.IncompleteRead(blanked(partial, key)) from error


def error_detail(error: urllib.error.HTTPError, key: str) -> str:
    return error_body(error, 2000, key).decode(errors="replace")


def read_within(response: http.client.HTTPResponse, most: int) -> bytes | None:
    """`response`'s whole body, or None as soon as it shows itself longer than `most` bytes.

    http.client's `length` left after the read means the body broke off before its declared end.
    """
    if response.length is not None and response.length > most:
        return None
    raw = response.read(most + 1)
    if len(raw) > most:
        return None
    if response.length:
        raise http.client.IncompleteRead(raw, response.length)
    return raw


def parsed(raw: bytes) -> Any:
    """Too deep a body raises ValueError: RecursionError would read as the service's own fault."""
    try:
        return json.loads(raw)
    except RecursionError:
        raise ValueError("the body nests deeper than the JSON decoder reads") from None


def _counted(usage: object) -> int | None:
    tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    whole = isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0
    return tokens if whole else None


class Embedder:
    """A model behind an API has no revision, so the endpoint's host names the provider instead."""

    def __init__(
        self, endpoint: str, model: str, query_prompt: str, key: str, dimensions: int = DIMENSIONS
    ):
        self.endpoint, self.model, self.query_prompt = endpoint, model, query_prompt
        self.provider, self.dimensions = urlsplit(endpoint).hostname, dimensions
        self.tokens = 0
        self._key = key

    def documents(self, texts: Sequence[str]) -> Iterator[tuple[list[int], np.ndarray]]:
        """An uncounted batch is refused: the `tokens` the build reports would be a guess."""
        for batch in map(list, batched(range(len(texts)), BATCH_TEXTS)):
            vectors, tokens = self._embedded([texts[i] for i in batch], DOCUMENTS_TIMEOUT_S)
            if tokens is None:
                raise EmbeddingFailed(
                    f"{self.endpoint} gave no token count for a batch", refusal="uncounted"
                )
            self.tokens += tokens
            yield batch, vectors

    def document(self, text: str) -> tuple[np.ndarray, int | None]:
        vectors, tokens = self._embedded([text], DOCUMENTS_TIMEOUT_S)
        return vectors[0], tokens

    def query(self, text: str, timeout: float | None = None) -> np.ndarray:
        wait = QUERY_TIMEOUT_S if timeout is None else timeout
        return self._embedded([self.query_prompt + text], wait)[0][0]

    def queries(self, texts: Sequence[str]) -> tuple[np.ndarray, int | None]:
        return self._embedded([self.query_prompt + text for text in texts], QUERY_TIMEOUT_S)

    def _embedded(self, texts: list[str], timeout: float) -> tuple[np.ndarray, int | None]:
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
            failure = f"{self.endpoint} answered {error.code}: {error_detail(error, self._key)}"
            wait = delay(error.headers)
            raise EmbeddingFailed(failure, status=error.code, retry_after=wait) from error
        most = len(texts) * self.dimensions * NUMBER_BYTES + REPLY_ALLOWANCE
        with response:
            raw = read_within(response, most)
        if raw is None:
            raise EmbeddingFailed(
                f"{self.endpoint} answered more than {most:,} bytes", refusal="oversized"
            )
        reply = parsed(raw)
        data = sorted(reply["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise EmbeddingFailed(
                f"{self.endpoint} did not answer each of its {len(texts)} inputs once",
                refusal="unmatched_inputs",
            )
        embeddings = [item["embedding"] for item in data]
        components = (c for vector in embeddings if isinstance(vector, list) for c in vector)
        # numpy would read a numeric string or a boolean as a number, which no component is.
        if any(isinstance(component, str | bool) for component in components):
            raise EmbeddingFailed(
                f"{self.endpoint} answered vectors that are not numbers of one shape",
                refusal="wrong_shape",
            )
        # A JSON integer too large for a double raises OverflowError, not ValueError.
        try:
            vectors = np.array(embeddings, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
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
        # Each vector is divided by its largest component before its length is taken, so that no
        # square overflows to an infinite length, which would scale it to zeros, or underflows to a
        # zero one, which would refuse a vector that has a direction.
        largest = np.abs(vectors).max(axis=1, keepdims=True)
        if not largest.all():
            raise EmbeddingFailed(
                f"{self.endpoint} answered a zero vector, which has no direction",
                refusal="zero_vector",
            )
        scaled = vectors / largest
        units = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
        return units.astype(np.float32), _counted(reply.get("usage"))
