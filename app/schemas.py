"""The API's request, response and error bodies, from which its OpenAPI schema is generated."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.generation import _undescribed
from ingest.build_index import PROMPT_CHUNKS

QUERY_CHARACTERS = 2000
SESSION_ID_CHARACTERS = 128
# Postgres text cannot hold a NUL, so a query holding one is refused before any stage runs.
NO_NUL = r"^[^\x00]*$"

Code = Literal["rate_limited", "budget_exhausted", "invalid_request", "upstream_error", "internal"]


class Body(BaseModel):
    """A body whose docstring stays a note on the code, out of the published schema."""

    model_config = ConfigDict(json_schema_extra=_undescribed)


class Question(Body):
    """A query and an optional session id; no other key, and no coercion."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, max_length=QUERY_CHARACTERS, pattern=NO_NUL)
    session_id: str | None = Field(default=None, max_length=SESSION_ID_CHARACTERS)


class ChatRequest(Question):
    """A question, and how many retrieved chunks the prompt takes.

    The query's length bounds its characters and not its BM25 terms, which retrieval caps once it
    has counted them, after the rewrite and the query's embedding are paid for.
    """

    top_k: int | None = Field(default=None, ge=1, le=PROMPT_CHUNKS)


class Citation(Body):
    """One citation: its marker in the answer, the chunk and page it cites, and its verdict."""

    marker: str
    chunk_id: str
    source_doc_id: str
    page_title: str
    url: str
    snippet: str
    score: float
    supported: bool


class Usage(Body):
    """Tokens of the turn's language-model calls, USD of every call; a figure unreported is null."""

    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


class ChatResponse(Body):
    """A cited answer; a value that does not exist, such as an uncited answer's ratio, is null."""

    answer: str
    citations: list[Citation]
    citation_supported_ratio: float | None
    trace_id: str | None
    model: str | None
    index_version: str
    usage: Usage
    latency_ms: int
    # What the daily cap charged the turn, an unreported cost at its most. The service always
    # sets it, though the published schema leaves it nullable.
    charged_usd: float | None = None


class CompareRequest(Question):
    """A question for each rung of the ladder to answer.

    Every rung that searches passes its top 8 to the generator, as the eval's rungs do, and
    closed_book passes none, so no `top_k` is taken.
    """


class Health(Body):
    """What is served and from which index."""

    status: Literal["ok"]
    git_sha: str
    index_version: str
    generator_model: str
    embedding_model: str
    reranker_model: str
    corpus: str
    doc_count: int
    chunk_count: int


class Model(Body):
    """A model's id as it is served, and its licence; null when none is on record for that id."""

    id: str
    license: str | None


class Models(Body):
    """The models a turn calls."""

    generator: Model
    judge: Model
    embedding: Model
    reranker: Model


class Limits(Body):
    """The limits the service enforces; a limit it does not enforce is null."""

    max_turns_per_hour: int | None
    max_output_tokens: int
    max_steps: int


class Meta(Body):
    """The models and licences, the corpus and its attribution, the pipeline served and limits."""

    models: Models
    corpus: str
    attribution: str
    pipeline: Literal["full"]
    limits: Limits
    public_mode: Literal["read_only"]


class Error(Body):
    """What failed, as one of five codes, and the id of the request it failed in."""

    code: Code
    message: str
    request_id: str


class Envelope(Body):
    """The body of every response that is not a 2xx."""

    error: Error


class Rung(Body):
    """One rung's cited answer, the titles of the passages it took, its latency and its usage.

    A rung that failed has no answer, citations, titles or usage, and names its failure in `error`.
    """

    name: Literal["closed_book", "bm25", "hybrid", "full"]
    label: str
    answer: str | None
    citations: list[Citation]
    passage_titles: list[str]
    latency_ms: int
    usage: Usage
    error: Error | None
    # What the daily cap charged the rung, a failed one too. The service always sets it, though
    # the published schema leaves it nullable.
    charged_usd: float | None = None


class CompareResponse(Body):
    """Each rung's answer to one question, in ladder order, from one trace."""

    rungs: list[Rung]
    trace_id: str | None
    latency_ms: int
