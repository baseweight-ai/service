"""The service's own limits: stage ceilings worked by hand, the daily cap, and a request's tab."""

import math
from datetime import UTC, datetime, timedelta, timezone

import pytest

from app import generation, rewrite, verification
from app.budget import Ceilings, DailyCap, Exhausted, Limited, Limiter, Tab, completion
from app.citations import Citation, labelled
from app.generation import GenerationFailed, ProviderError, Usage
from app.retrieval import RERANKER_MODEL, Hit

GENERATOR, JUDGE, EMBEDDER = "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "Qwen/Qwen3-Embedding-0.6B"
CEILINGS = Ceilings(GENERATOR, JUDGE, EMBEDDER, RERANKER_MODEL, query_prompt="Query: ")
PACIFIC = timezone(timedelta(hours=-7))


def hit(text):
    """A retrieved chunk holding `text`."""
    return Hit(1, "7", 0, 1, text, "v1", 0.5, "Larkmoor")


class Clock:
    """A wall clock that reads the time it is set to."""

    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def test_a_completion_reads_each_byte_it_sends_as_a_token_and_writes_its_own_output_limit():
    body = {
        "messages": [{"role": "system", "content": "ab"}, {"role": "user", "content": "éa"}],
        "max_completion_tokens": 10,
    }
    # "ab" is 2 bytes and "éa" 3, é taking two in UTF-8: 5 tokens read at $0.15 per million,
    # $0.00000075, and the 10 the body allows written at $0.60 per million, $0.000006.
    assert completion(GENERATOR, body) == pytest.approx(0.00000675)
    assert completion("unlisted/model", body) is None


def test_retrieval_reads_each_query_behind_its_prompt_and_each_pair_in_the_rerankers_template():
    # The embedding: "Query: ab" is 9 bytes and "Query: c" 8, each with its end-of-text token,
    # 19 tokens. The rerank reads each candidate beside the first query in the reranker's
    # 74-token template: (74 + 2 + 2) + (74 + 2 + 3) = 157. 176 tokens at $0.010 per million.
    assert CEILINGS.retrieval(["ab", "c"], [hit("de"), hit("fgh")]) == pytest.approx(0.00000176)


def test_a_retrieval_that_failed_before_its_candidates_were_read_is_bounded_by_its_embedding():
    # No candidate was read, so no rerank call was made: the embedding's 19 tokens as above, at
    # $0.010 per million.
    assert CEILINGS.retrieval(["ab", "c"]) == pytest.approx(0.00000019)


def test_generation_and_judging_are_bounded_by_the_requests_they_send():
    question, chunks = "Where is Larkmoor?", [hit("Larkmoor > History.\nIt grew up by a ford.")]
    assert CEILINGS.rewrite(question) == completion(GENERATOR, rewrite.request_body(question))
    # The retry resends generation's one request, so it is read and written twice at most.
    sent = completion(GENERATOR, generation.request_body(question, labelled(chunks)))
    assert CEILINGS.generation(question, chunks) == pytest.approx(2 * sent)
    answer = "It grew up by a ford. Its mill closed."
    cited = [Citation("c1", "It grew up by a ford.", chunks[0], 0, 21)] * 2
    each = completion(JUDGE, verification.request_body(answer, cited[0]))
    assert CEILINGS.verification(answer, cited) == pytest.approx(2 * each)
    assert CEILINGS.verification(answer, []) == 0.0
    # closed_book's request is its own prompt and the question with no passage, sent twice at most.
    book = generation.CLOSED_BOOK
    recalled = completion(GENERATOR, generation.request_body(question, {}, book.system))
    assert CEILINGS.generation(question, [], book) == pytest.approx(2 * recalled)


def test_a_role_whose_model_has_no_price_or_window_has_no_ceiling_and_a_start_is_refused():
    unpriced = Ceilings("unlisted/generator", JUDGE, EMBEDDER, "unlisted/reranker", "Query: ")
    assert unpriced.rewrite("q") is None and unpriced.retrieval(["q"], [hit("x")]) is None
    assert CEILINGS.bounded() is CEILINGS
    with pytest.raises(RuntimeError, match="cannot bound the generator and the reranker:"):
        unpriced.bounded()


def test_the_cap_admits_while_the_days_charges_are_under_it_and_refuses_once_they_reach_it():
    cap = DailyCap(0.25, Clock(datetime(2026, 10, 20, 12, tzinfo=UTC)))
    cap.admit()
    cap.charge(0.125)
    cap.admit()
    cap.charge(0.125)
    # $0.125 twice is $0.25, the cap itself, exactly in binary as in decimal.
    assert cap.spent() == 0.25
    with pytest.raises(Exhausted):
        cap.admit()


def test_the_day_is_utcs_so_the_count_starts_again_at_midnight_utc():
    clock = Clock(datetime(2026, 10, 20, 16, 59, tzinfo=PACIFIC))
    cap = DailyCap(0.15, clock)
    cap.charge(0.15)
    with pytest.raises(Exhausted):
        cap.admit()
    # 17:00 at UTC-7 is midnight UTC: a new day, though still 2026-10-20 where the clock reads.
    clock.now = datetime(2026, 10, 20, 17, 0, tzinfo=PACIFIC)
    assert cap.spent() == 0.0
    cap.admit()


def test_a_stage_is_charged_its_reported_cost_or_its_ceiling_where_none_was_reported():
    tab = Tab()
    with tab.stage(0.02) as paid:
        paid(0.001)
    with tab.stage(0.02) as paid:
        paid(None)
    with tab.stage(0.02):
        pass
    # $0.001 reported, then $0.02 for each stage whose cost went unreported: $0.041.
    assert tab.usd == pytest.approx(0.041)


def test_a_stage_that_learns_more_as_it_runs_may_lower_its_ceiling():
    tab = Tab()
    with tab.stage(0.02) as paid:
        paid.ceiling = 0.005
        paid(None)
    assert tab.usd == pytest.approx(0.005)


def refused(status, spent):
    """A whole error response's ProviderError, after attempts that cost `spent`."""
    error = ProviderError("the provider answered an error", status)
    error.usage = spent
    return error


@pytest.mark.parametrize(
    "error, charged",
    [
        # A whole error response bills nothing, so a refusal costs what came before it.
        (refused(429, Usage(cost_usd=0.003)), 0.003),
        (refused(429, Usage(cost_usd=None)), 0.02),
        # With no response the call may still have been billed, so the stage's ceiling.
        (ProviderError("the provider timed out"), 0.02),
        # Each attempt of a generation that failed answered, and was counted.
        (GenerationFailed(["invalid", "invalid"], Usage(cost_usd=0.004)), 0.004),
        (GenerationFailed(["invalid", "invalid"], Usage(cost_usd=None)), 0.02),
        (KeyError("anything else"), 0.02),
    ],
    ids=["refused", "refused-unpriced", "unanswered", "invalid", "invalid-unpriced", "other"],
)
def test_a_failed_stage_is_charged_what_its_error_shows_it_cost_or_else_its_ceiling(error, charged):
    tab = Tab()
    with pytest.raises(type(error)):
        with tab.stage(0.02):
            raise error
    assert tab.usd == pytest.approx(charged)


def test_an_unknown_cost_with_no_ceiling_is_infinite_so_the_cap_refuses_the_rest_of_the_day():
    tab, cap = Tab(), DailyCap(0.15, Clock(datetime(2026, 10, 20, 12, tzinfo=UTC)))
    with tab.stage(None) as paid:
        paid(None)
    cap.charge(tab.usd)
    assert tab.usd == math.inf
    with pytest.raises(Exhausted):
        cap.admit()


def test_a_client_is_admitted_its_limit_in_any_hour_and_refused_until_its_earliest_leaves_it():
    clock = Clock(1000.25)
    limiter = Limiter(2, 3600.0, clock)
    limiter.admit("a")
    clock.now = 1100.0
    limiter.admit("a")
    clock.now = 1500.0
    with pytest.raises(Limited) as refused:
        limiter.admit("a")
    # The earliest admission, at 1,000.25 s, leaves the hour at 4,600.25 s: 3,100.25 s from now,
    # rounded up to whole seconds.
    assert refused.value.retry_after == 3101
    # Another client is counted apart, and admitting it forgets no client still in its hour.
    limiter.admit("b")
    with pytest.raises(Limited):
        limiter.admit("a")
    # An admission one whole hour old has left it.
    clock.now = 4600.25
    limiter.admit("a")


def test_a_refused_request_is_not_counted_so_asking_again_does_not_lengthen_the_wait():
    clock = Clock(0.0)
    limiter = Limiter(1, 3600.0, clock)
    limiter.admit("a")
    for asked in (10.0, 1800.0, 3599.0):
        clock.now = asked
        with pytest.raises(Limited):
            limiter.admit("a")
    clock.now = 3600.0
    limiter.admit("a")
