"""The service's own limits: a daily cap on what every request's calls spend, and on each client.

Each stage that calls a model holds the most it could cost against the day before it runs, and a
call whose cost went unreported is counted at that most, since a cap that counted it as nothing
would let an unpriced spend through unseen: the text the service sent it, read a token to a byte up
to its model's context window, and its output limit written. The counts live in this process, so a
restart starts them again.
"""

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from app import generation, rewrite, verification
from app.citations import Citation, labelled
from app.generation import (
    SERVED,
    GenerationFailed,
    GenerationTruncated,
    Prompt,
    ProviderError,
)
from app.retrieval import EMBEDDING_PRICES, RERANKER_PRICES, Hit
from app.verification import JudgeFailed, JudgeTruncated

DAILY_CAP_USD = 0.15
CHATS_PER_HOUR = 20
# What 20 chats an hour spend buys in comparisons of four rungs: over four questions on 2026-10-20
# the means were $0.00463359 a comparison and $0.00175760 a chat, and 20 x that ratio = 7.586.
COMPARISONS_PER_HOUR = 7
HOUR_S = 3600.0
# The tokens DeepInfra's reranker billed for one one-byte candidate beside a one-byte query, on
# 2026-10-20: the template it wraps every pair in, with a token over for each of the two texts.
RERANK_PAIR_TOKENS = 74
# Each model's context window in tokens, as Groq's model pages and DeepInfra's model records gave
# them on 2026-10-20. A provider bills no input past its model's window, whatever it is sent.
CONTEXT_TOKENS = {
    "openai/gpt-oss-120b": 131_072,
    "qwen/qwen3.8-27b": 131_072,
    "Qwen/Qwen3-Embedding-0.6B": 32_768,
    "Qwen/Qwen3-Reranker-0.6B": 32_768,
}


def _summed(*costs: float | None) -> float | None:
    """The sum of `costs`, None if any one of them is."""
    return None if None in costs else sum(costs)


def _bytes(text: str) -> int:
    """The UTF-8 bytes of `text`."""
    return len(text.encode())


def _read(model: str, size: int) -> int:
    """The tokens one input of `size` bytes to `model` can bill: no more than its window holds."""
    return min(size, CONTEXT_TOKENS.get(model, size))


def sent(body: Mapping[str, Any]) -> int:
    """The bytes of a chat request's messages, as many as the tokens it can be billed for reading.

    A tokenizer reads every byte of a text into a token and no token from no byte, so a text is
    never more tokens than bytes. The template a provider wraps around the messages is covered
    too: each fixed prompt's bytes outnumber its tokens and the template's together, as measured
    calls show.
    """
    return sum(_bytes(message["content"]) for message in body["messages"])


def completion(model: str, body: Mapping[str, Any]) -> float | None:
    """The most a request `body` to `model` bills: its bytes read and its output limit written."""
    price = generation.PRICES.get(model)
    if price is None:
        return None
    return _read(model, sent(body)) * price.input + body["max_completion_tokens"] * price.output


@dataclass(frozen=True)
class Ceilings:
    """The most each stage of a chat can bill, from the requests it sends to the models named.

    Each is None where a model it calls has no price on record.
    """

    generator: str
    judge: str
    embedding: str
    reranker: str
    query_prompt: str

    def rewrite(self, query: str) -> float | None:
        """The rewrite's request for `query`."""
        return completion(self.generator, rewrite.request_body(query))

    def retrieval(
        self, queries: Sequence[str], ranking: Sequence[Hit] | None = None
    ) -> float | None:
        """The embedding of `queries`, and the rerank of `ranking` once it has been read.

        Each query is read behind the embedder's prompt with an end-of-text token, and each
        candidate beside the first query in the reranker's template, each up to its model's
        window. Without a ranking no rerank call was made, since retrieval reads its candidates
        before it reranks them.
        """
        texts = sum(
            _read(self.embedding, _bytes(self.query_prompt + query) + 1) for query in queries
        )
        embedded = (
            None if (price := EMBEDDING_PRICES.get(self.embedding)) is None else texts * price
        )
        if ranking is None:
            return embedded
        pairs = sum(
            _read(self.reranker, RERANK_PAIR_TOKENS + _bytes(queries[0]) + _bytes(hit.text))
            for hit in ranking
        )
        reranked = None if (price := RERANKER_PRICES.get(self.reranker)) is None else pairs * price
        return _summed(embedded, reranked)

    def generation(
        self, question: str, chunks: Sequence[Hit], prompt: Prompt = SERVED
    ) -> float | None:
        """Generation's request for `question` over `chunks` under `prompt`, sent twice at most."""
        sources = labelled(chunks)
        once = completion(self.generator, generation.request_body(question, sources, prompt.system))
        return None if once is None else once * generation.ATTEMPTS

    def verification(self, answer: str, citations: Sequence[Citation[Hit]]) -> float | None:
        """The judge's request for each of `citations` in `answer`, as each may be judged."""
        requests = (verification.request_body(answer, citation) for citation in citations)
        return _summed(*(completion(self.judge, body) for body in requests))

    def bounded(self) -> "Ceilings":
        """These ceilings, refused where a role's model has no price on record."""
        priced = {
            "the generator": self.generator in generation.PRICES,
            "the judge": self.judge in generation.PRICES,
            "the embedder": self.embedding in EMBEDDING_PRICES,
            "the reranker": self.reranker in RERANKER_PRICES,
        }
        if unbounded := [role for role, on_record in priced.items() if not on_record]:
            raise RuntimeError(
                f"the daily cap cannot bound {' and '.join(unbounded)}: no price is on record"
                " for its model"
            )
        return self


class Exhausted(Exception):
    """The day's charges have reached the cap, so no request that could spend more is started."""


def _now() -> datetime:
    """The time now, in UTC."""
    return datetime.now(UTC)


@dataclass(frozen=True)
class Hold:
    """What a running stage holds against the day it was made on, in USD."""

    day: date
    usd: float


class DailyCap:
    """What the requests charged since midnight UTC spent and hold, admitting more only under `usd`.

    A stage is refused a hold that would take the day past the cap, so requests running at once
    cannot take it past either, and a hold made before midnight takes nothing from the new day.
    """

    def __init__(self, usd: float = DAILY_CAP_USD, now: Callable[[], datetime] = _now):
        self.usd, self._now = usd, now
        self._lock = threading.Lock()
        self._day: date | None = None
        self._spent = 0.0

    def _today(self) -> float:
        """The day's charges, begun again whenever the UTC date has changed since the last read."""
        if (day := self._now().astimezone(UTC).date()) != self._day:
            self._day, self._spent = day, 0.0
        return self._spent

    def spent(self) -> float:
        """What the requests charged so far today spent."""
        with self._lock:
            return self._today()

    def admit(self) -> None:
        """Refuse a request with Exhausted once the day's charges have reached the cap."""
        with self._lock:
            if self._today() >= self.usd:
                raise Exhausted(f"the day's charges have reached the cap of ${self.usd}")

    def _held(self, held: Hold | None) -> float:
        """What today's charges hold for `held`: nothing for a hold made on a day that has ended."""
        return held.usd if held is not None and held.day == self._day else 0.0

    def hold(self, usd: float | None, held: Hold | None = None) -> Hold:
        """`usd` held against today in place of `held`, refused with Exhausted past the cap.

        A stage whose cost has no finite bound is refused whatever the cap; only a rise is refused.
        """
        with self._lock:
            today = self._today()
            if usd is None or not math.isfinite(usd):
                raise Exhausted("a stage whose cost has no bound is not started")
            already = self._held(held)
            if usd > already and today - already + usd > self.usd:
                raise Exhausted(f"the day's charges and holds would pass the cap of ${self.usd}")
            self._spent = today - already + usd
            return Hold(self._day, usd)

    def charge(self, usd: float, held: Hold | None = None) -> None:
        """Add `usd`, what a request spent, to the day's charges in place of what it `held`."""
        with self._lock:
            today = self._today()
            self._spent = today - self._held(held) + usd


class Limited(Exception):
    """A client has made all the requests its window allows: `retry_after` whole seconds remain."""

    def __init__(self, retry_after: int):
        super().__init__(retry_after)
        self.retry_after = retry_after


class Limiter:
    """At most `limit` requests from each client in any `window_s`, counted as they are admitted.

    A refused request is not counted, so asking again while refused does not lengthen the wait,
    and a client none of whose admissions is still in the window is forgotten.
    """

    def __init__(
        self, limit: int, window_s: float = HOUR_S, clock: Callable[[], float] = time.monotonic
    ):
        self.limit, self.window_s, self._clock = limit, window_s, clock
        self._lock = threading.Lock()
        # Clients in the order of their newest admission, so those the window has left come first
        # and are forgotten without the others being read.
        self._admitted: OrderedDict[str, deque[float]] = OrderedDict()

    def admit(self, client: str) -> None:
        """Count a request from `client`, or refuse it with Limited once its window is full."""
        with self._lock:
            now = self._clock()
            # An admission exactly one window old has left it.
            since = now - self.window_s
            while self._admitted and next(iter(self._admitted.values()))[-1] <= since:
                self._admitted.popitem(last=False)
            times = self._admitted.get(client, deque())
            while times and times[0] <= since:
                times.popleft()
            if len(times) >= self.limit:
                # A limit of 0 leaves no admission to wait out, so the wait is the whole window.
                raise Limited(math.ceil(times[0] - since if times else self.window_s))
            times.append(now)
            self._admitted[client] = times
            self._admitted.move_to_end(client)


def billed(error: Exception) -> float | None:
    """What a failed stage's error shows it spent, None where a call may have billed unseen.

    A whole error response bills nothing, so a provider's refusal costs what came before it, and a
    stage that failed on what a model said was answered, and counted, by every call it made.
    """
    if isinstance(error, ProviderError):
        return error.usage.cost_usd if error.status is not None and error.usage else None
    if isinstance(error, GenerationFailed | GenerationTruncated | JudgeFailed | JudgeTruncated):
        return error.usage.cost_usd
    return None


class Bill:
    """What a stage reports it cost, and the ceiling it holds against the day while it runs.

    A stage may change its ceiling as it learns more; a rise is held too, refused past the cap.
    """

    def __init__(self, cap: DailyCap, ceiling: float | None):
        self._cap, self._held, self.cost = cap, cap.hold(ceiling), None

    @property
    def ceiling(self) -> float:
        return self._held.usd

    @ceiling.setter
    def ceiling(self, usd: float | None) -> None:
        self._held = self._cap.hold(usd, self._held)

    def __call__(self, cost: float | None) -> None:
        self.cost = cost

    def settled(self, cost: float | None) -> float:
        """`cost`, or the ceiling held where it is unknown, charged in place of the hold.

        A cost not finite or below zero is none a provider bills, so it counts as unknown.
        """
        known = cost is not None and math.isfinite(cost) and cost >= 0
        charged = cost if known else self.ceiling
        self._cap.charge(charged, self._held)
        return charged


class Tab:
    """What one request has been charged so far, `usd`, each stage held against `cap` as it runs."""

    def __init__(self, cap: DailyCap) -> None:
        self.cap, self.usd = cap, 0.0

    @contextmanager
    def stage(self, ceiling: float | None) -> Iterator[Bill]:
        """A stage's block, which reports its cost by calling the bill it is given.

        Its ceiling is held before the block runs, so a stage the day has no room for is refused
        with Exhausted before it calls anything. A cost left unreported, or a failure whose error
        does not show what it cost, is charged the ceiling held.
        """
        bill = Bill(self.cap, ceiling)
        try:
            yield bill
        except Exception as error:
            self.usd += bill.settled(billed(error))
            raise
        self.usd += bill.settled(bill.cost)


@dataclass(frozen=True)
class Limits:
    """What a request is held to: its ceilings, the daily cap, and its client's hourly limits."""

    ceilings: Ceilings
    cap: DailyCap = field(default_factory=DailyCap)
    chats: Limiter = field(default_factory=lambda: Limiter(CHATS_PER_HOUR))
    comparisons: Limiter = field(default_factory=lambda: Limiter(COMPARISONS_PER_HOUR))
