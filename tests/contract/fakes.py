"""The API over fake stages that record what reached them: no database, model or provider."""

import json
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import anyio
from psycopg.rows import tuple_row
from starlette.testclient import TestClient

from app.api import Settings, Stages, create_app
from app.citations import bind, labelled
from app.db import Index
from app.generation import Generation, Usage
from app.retrieval import RERANKER_MODEL, Hit, Retrieval
from app.rewrite import Rewrite
from app.verification import Verdict, Verification
from tests.integration.test_generation import FORD, MILL
from tests.unit.test_budget import EMBEDDER, GENERATOR, JUDGE

GOLDEN = Path(__file__).parents[2] / "openapi.json"
ORIGIN = "https://site.example"
QUESTION = {"query": "Where is Larkmoor, and what closed there?"}
SETTINGS = Settings(
    git_sha="0123456789abcdef0123456789abcdef01234567",
    corpus="fixture-corpus",
    attribution="Fixture text, CC BY-SA 4.0.",
    page_url=lambda source_doc_id, title: f"https://pages.example/{source_doc_id}/{title}",
    origins=(ORIGIN,),
)

TITLES = {"7": "Larkmoor", "9": "Elsewhere"}
HITS = [
    replace(hit, title=TITLES[hit.source_doc_id])
    for hit in [
        Hit(11, "7", 0, 2, "Larkmoor > History.\nThe hamlet grew up around a ford.", "v1", 0.032),
        Hit(12, "7", 2, 4, "Larkmoor > Industry.\nThe mill closed in 1901.", "v1", 0.031),
        *(
            Hit(20 + i, "9", i, i + 1, f"Elsewhere > Part {i}.\nNo word on it.", "v1", 0.01)
            for i in range(8)
        ),
    ]
]


@dataclass(frozen=True)
class Runs:
    """A stand-in for whatever runs a model, named by the model it runs."""

    model: str
    # As an embedder's, the prompt put before each query: none, as nothing is embedded.
    query_prompt: str = ""


class Connection:
    """A connection that only records whether it was closed."""

    def __init__(self, autocommit, row_factory):
        self.autocommit, self.row_factory, self.closed = autocommit, row_factory, False

    def close(self):
        self.closed = True


class Service:
    """Fake stages: the reply, verdicts and failures are set by keyword, the calls recorded."""

    answer = f"{FORD} {MILL}"
    claims = ((FORD, "c1"), (MILL, "c2"))
    verdicts = None  # every citation supported
    model = GENERATOR
    generated_usage = Usage(1000, 0, 200, 0.00027)
    verified_usage = Usage(600, 0, 12, 0.000528)
    recalled_answer = "Larkmoor is a hamlet that grew up around a ford."
    recalled_usage = Usage(500, 0, 80, 0.000123)
    ranking, retrieved_cost = HITS, 0.0
    rewritten = Rewrite((), False, Usage())
    index = Index("v1", 2, 10)
    implied = "v1"
    connection = {"autocommit": True, "row_factory": tuple_row}
    embedder, generator, judge = Runs(EMBEDDER), Runs(GENERATOR), Runs(JUDGE)
    scorer = Runs(RERANKER_MODEL)
    # The seconds each stage takes by the fake clock, which moves only as stages run. Each is exact
    # in binary, so a turn's latency is their sum to the millisecond.
    took = {
        "rewrite": 0.125,
        "retrieve": 0.5,
        "lexical": 0.25,
        "fused": 0.375,
        "generate": 1.0,
        "closed_book": 0.75,
        "verify": 0.25,
    }

    def __init__(self, fails=None, **changes):
        self.__dict__.update(changes)
        self.fails = fails or {}
        self.connections, self.questions, self.prompts, self.judged = [], [], [], []
        self.handed, self.rewrites, self.sub_queries, self.searched = [], [], [], []
        self.recalled = []
        # A comparison's rungs run their stages at once, so the clock moves under a lock.
        self.now, self._ticking = 1.0, threading.Lock()

    def _fail(self, stage):
        if stage in self.fails:
            raise self.fails[stage]

    def _ran(self, stage):
        """Move the clock on by the time `stage` takes, then fail it if it is set to fail."""
        with self._ticking:
            self.now += self.took[stage]
        self._fail(stage)

    def connect(self):
        self.connections.append(Connection(**self.connection))
        return self.connections[-1]

    def rewrite(self, query, generator):
        self.handed.append(generator)
        self.rewrites.append(query)
        self._ran("rewrite")
        return self.rewritten

    def retrieve(self, query, sub_queries, embedder, scorer, reranking):
        self.handed.extend((embedder, scorer))
        self._ran("retrieve")
        self.questions.append(query)
        self.sub_queries.append(tuple(sub_queries))
        # As the real stage does, the candidates are handed out before they are reranked.
        reranking(list(self.ranking))
        self._fail("rerank")
        return Retrieval(list(self.ranking), self.retrieved_cost)

    def lexical(self, query):
        self._ran("lexical")
        self.searched.append(("lexical", query))
        return Retrieval(list(self.ranking), 0.0)

    def fused(self, query, embedder):
        self.handed.append(embedder)
        self._ran("fused")
        self.searched.append(("fused", query))
        return Retrieval(list(self.ranking), self.retrieved_cost)

    def generate(self, question, chunks, generator):
        self.handed.append(generator)
        self.prompts.append((question, list(chunks)))
        self._ran("generate")
        bound = bind(self.answer, self.claims, labelled(chunks))
        return Generation(self.answer, bound, self.model, self.generated_usage)

    def closed_book(self, question, generator):
        self.handed.append(generator)
        self.recalled.append(question)
        self._ran("closed_book")
        bound = bind(self.recalled_answer, (), {})
        return Generation(self.recalled_answer, bound, self.model, self.recalled_usage)

    def verify(self, generation, judge):
        self.handed.append(judge)
        self.judged.append(generation)
        self._ran("verify")
        citations = generation.bound.citations
        supported = tuple(self.verdicts or [True] * len(citations))
        unsupported = tuple(c.marker for c, ok in zip(citations, supported) if not ok)
        ratio = generation.bound.supported_ratio(supported)
        overlaps = (1.0,) * len(citations)
        verdicts = tuple(Verdict(supported=ok) for ok in supported)
        return Verification(overlaps, verdicts, ratio, unsupported, JUDGE, self.verified_usage)

    def stages(self):
        return Stages(
            connect=self.connect,
            rewrite=self.rewrite,
            retrieve=self.retrieve,
            lexical=self.lexical,
            fused=self.fused,
            closed_book=self.closed_book,
            index=lambda conn: self.index,
            generate=self.generate,
            verify=self.verify,
            embedder=self.embedder,
            scorer=self.scorer,
            generator=self.generator,
            judge=self.judge,
            index_version=self.implied,
            # The clock reads where the stages have moved it, so a latency is the time they took.
            clock=lambda: self.now,
        )


def client(service, limits=None):
    """A test client of the API over `service`'s stages; an exception escaping it fails the test."""
    return TestClient(create_app(SETTINGS, service.stages(), limits))


def posted(service, body=QUESTION, **headers):
    """The response to `body` posted to /v1/chat over `service`'s stages."""
    return client(service).post("/v1/chat", json=body, headers=headers)


def posted_raw(service, receive, headers=()):
    """The status, headers and JSON body answering a raw ASGI chat whose body `receive` gives."""
    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat",
        "raw_path": b"/v1/chat",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), *headers],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    anyio.run(create_app(SETTINGS, service.stages()), scope, receive, send)
    [start] = [message for message in sent if message["type"] == "http.response.start"]
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    answered = {name.decode(): value.decode() for name, value in start["headers"]}
    return start["status"], answered, json.loads(body)
