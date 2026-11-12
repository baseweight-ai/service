from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.generation import _undescribed
from ingest.build_index import PROMPT_CHUNKS

QUERY_CHARACTERS = 2000
SESSION_ID_CHARACTERS = 128
# Postgres text cannot hold a NUL, so a query holding one is refused before any stage runs.
NO_NUL = r"^[^\x00]*$"

Code = Literal["rate_limited", "budget_exhausted", "invalid_request", "upstream_error", "internal"]
# The served pipeline's stages in the order it runs them; the dense and BM25 arms run at once.
StageName = Literal["rewrite", "embed", "dense", "bm25", "fuse", "rerank", "generate", "verify"]


class Body(BaseModel):
    """A body whose docstring stays a note on the code, out of the published schema."""

    model_config = ConfigDict(json_schema_extra=_undescribed)


class Question(Body):
    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, max_length=QUERY_CHARACTERS, pattern=NO_NUL)
    session_id: str | None = Field(default=None, max_length=SESSION_ID_CHARACTERS)


class ChatRequest(Question):
    """The query's length bounds characters, not BM25 terms, which are capped after paid calls."""

    top_k: int | None = Field(default=None, ge=1, le=PROMPT_CHUNKS)


class Citation(Body):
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
    answer: str
    citations: list[Citation]
    citation_supported_ratio: float | None
    trace_id: str | None
    model: str | None
    index_version: str
    usage: Usage
    latency_ms: int
    # The cap's charge, an unreported cost at its most; always set, though the schema allows null.
    charged_usd: float | None = None


class CompareRequest(Question):
    """Takes no `top_k`: each rung that searches passes its top 8, as the eval's rungs do."""


class Health(Body):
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
    id: str
    license: str | None


class Models(Body):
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
    models: Models
    corpus: str
    attribution: str
    pipeline: Literal["full"]
    limits: Limits
    public_mode: Literal["read_only"]


class Error(Body):
    code: Code
    message: str
    request_id: str


class Envelope(Body):
    error: Error


class Stage(Body):
    """Whether a rung's pipeline runs this stage, whatever became of the rung's run."""

    name: StageName
    runs: bool


class Rung(Body):
    """A failed rung names its failure in `error`, with no answer, citations, titles or usage.

    Its `stages` are its pipeline's, every stage listed, so a failed rung's are an answered one's.
    """

    name: Literal["closed_book", "bm25", "hybrid", "full"]
    label: str
    answer: str | None
    citations: list[Citation]
    passage_titles: list[str]
    stages: list[Stage]
    latency_ms: int
    usage: Usage
    error: Error | None
    # The cap's charge, a failed rung's too; always set, though the schema allows null.
    charged_usd: float | None = None


class CompareResponse(Body):
    """`rungs` is in ladder order."""

    rungs: list[Rung]
    trace_id: str | None
    latency_ms: int
