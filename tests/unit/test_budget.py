"""The service's own limits: stage ceilings worked by hand, the daily cap, and a request's tab."""

import math
from collections import deque
from datetime import UTC, datetime, timedelta, timezone

import pytest

from app import budget, generation, rewrite, verification
from app.budget import Ceilings, DailyCap, Exhausted, Limited, Limiter, Tab, completion
from app.citations import Citation, labelled
from app.generation import GenerationFailed, ProviderError, Usage
from app.retrieval import RERANKER_MODEL, Hit

GENERATOR, JUDGE, EMBEDDER = "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "Qwen/Qwen3-Embedding-0.6B"
CEILINGS = Ceilings(GENERATOR, JUDGE, EMBEDDER, RERANKER_MODEL, query_prompt="Query: ")
PACIFIC = timezone(timedelta(hours=-7))
NOON = datetime(2026, 10, 20, 12, tzinfo=UTC)


def hit(text):
    """A retrieved chunk holding `text`."""
    return Hit(1, "7", 0, 1, text, "v1", 0.5, "Larkmoor")


class Clock:
    """A wall clock that reads the time it is set to."""

    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def tabbed(usd=1.0):
    """A request's tab, and the day's cap of `usd` that its stages are held against."""
    cap = DailyCap(usd, Clock(NOON))
    return Tab(cap), cap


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


@pytest.mark.parametrize("role", ["generator", "judge", "embedder", "reranker"])
def test_each_role_whose_model_has_no_price_refuses_the_start_by_its_name(role):
    models = {
        "generator": GENERATOR,
        "judge": JUDGE,
        "embedder": EMBEDDER,
        "reranker": RERANKER_MODEL,
    }
    unpriced = Ceilings(*{**models, role: f"unlisted/{role}"}.values(), query_prompt="Query: ")
    with pytest.raises(RuntimeError, match=f"cannot bound the {role}: no price is on record"):
        unpriced.bounded()


def test_the_cap_admits_while_the_days_charges_are_under_it_and_refuses_once_they_reach_it():
    cap = DailyCap(0.25, Clock(NOON))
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
    tab, cap = tabbed()
    with tab.stage(0.02) as paid:
        paid(0.001)
    with tab.stage(0.02) as paid:
        paid(None)
    with tab.stage(0.02):
        pass
    # $0.001 reported, then $0.02 for each stage whose cost went unreported: $0.041.
    assert (tab.usd, cap.spent()) == (pytest.approx(0.041), pytest.approx(0.041))


def test_a_stage_holds_its_ceiling_while_it_runs_and_is_charged_its_cost_in_its_place():
    tab, cap = tabbed(0.10)
    with tab.stage(0.06) as paid:
        assert cap.spent() == pytest.approx(0.06)
        paid(0.01)
    assert (tab.usd, cap.spent()) == (pytest.approx(0.01), pytest.approx(0.01))


def test_a_stage_whose_hold_would_take_the_day_past_the_cap_is_refused_before_it_runs():
    first, cap = tabbed(0.10)
    second, ran = Tab(cap), []
    with first.stage(0.06):
        # $0.06 is held, so another $0.06 would take the day to $0.12, past the cap of $0.10.
        with pytest.raises(Exhausted):
            with second.stage(0.06):
                ran.append("refused")
        # $0.04 more takes the day to the cap and no further.
        with second.stage(0.04) as paid:
            ran.append("held")
            paid(0.04)
    # The first stage reported nothing, so it is charged its ceiling: $0.06 and $0.04 in all.
    assert (ran, cap.spent()) == (["held"], pytest.approx(0.10))


def test_a_stage_that_learns_more_as_it_runs_may_lower_its_ceiling():
    tab, cap = tabbed()
    with tab.stage(0.02) as paid:
        paid.ceiling = 0.005
        assert cap.spent() == pytest.approx(0.005)
        paid(None)
    assert (tab.usd, cap.spent()) == (pytest.approx(0.005), pytest.approx(0.005))


def test_a_rise_in_a_stages_ceiling_is_held_too_and_refused_past_the_cap():
    tab, cap = tabbed(0.10)
    with pytest.raises(Exhausted):
        with tab.stage(0.03) as paid:
            # Another request's charge leaves $0.05: a rise to $0.08 would need $0.05 more.
            cap.charge(0.05)
            paid.ceiling = 0.08
    # The stage failed on the refused rise, so it is charged the $0.03 it held.
    assert (tab.usd, cap.spent()) == (pytest.approx(0.03), pytest.approx(0.08))


def test_a_hold_made_before_midnight_utc_takes_nothing_from_the_new_day():
    clock = Clock(datetime(2026, 10, 20, 23, 59, 59, tzinfo=UTC))
    cap = DailyCap(0.10, clock)
    tab = Tab(cap)
    with tab.stage(0.06) as paid:
        clock.now = datetime(2026, 10, 21, 0, 0, 1, tzinfo=UTC)
        paid(0.01)
    # The new day held nothing for the stage, so none of its $0.06 comes back off the new day,
    # which counts the stage's cost of $0.01 alone.
    assert cap.spent() == pytest.approx(0.01)


def refused(status, spent):
    """A whole error response's ProviderError, after attempts that cost `spent`."""
    error = ProviderError("the provider answered an error", status)
    error.usage = spent
    return error


def timed_out(spent):
    """A timeout as `asked` raises it: no status, and `spent` for the attempts before it."""

    def provider(body):
        raise TimeoutError("timed out")

    with pytest.raises(ProviderError) as raised:
        generation.asked(provider, {}, spent)
    return raised.value


@pytest.mark.parametrize(
    "error, charged",
    [
        # A whole error response bills nothing, so a refusal costs what came before it.
        (refused(429, Usage(cost_usd=0.003)), 0.003),
        (refused(429, Usage(cost_usd=None)), 0.02),
        # With no response the call may still have been billed, so the stage's ceiling, whatever
        # the attempts before it cost.
        (timed_out(Usage(cost_usd=0.003)), 0.02),
        # Each attempt of a generation that failed answered, and was counted.
        (GenerationFailed(["invalid", "invalid"], Usage(cost_usd=0.004)), 0.004),
        (GenerationFailed(["invalid", "invalid"], Usage(cost_usd=None)), 0.02),
        (KeyError("anything else"), 0.02),
    ],
    ids=["refused", "refused-unpriced", "unanswered", "invalid", "invalid-unpriced", "other"],
)
def test_a_failed_stage_is_charged_what_its_error_shows_it_cost_or_else_its_ceiling(error, charged):
    tab, cap = tabbed()
    with pytest.raises(type(error)):
        with tab.stage(0.02):
            raise error
    assert (tab.usd, cap.spent()) == (pytest.approx(charged), pytest.approx(charged))


@pytest.mark.parametrize("usd", [0.15, math.inf], ids=["capped", "uncapped"])
def test_a_stage_with_no_ceiling_is_refused_before_it_runs_whatever_the_cap(usd):
    tab, cap = tabbed(usd)
    ran = []
    with pytest.raises(Exhausted):
        with tab.stage(None):
            ran.append("unbounded")
    assert (ran, tab.usd, cap.spent()) == ([], 0.0, 0.0)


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


def test_each_admission_reads_the_clock_and_counts_under_the_limiters_lock():
    # Without the lock two admissions at once can both find room: a race admitted 29 against a
    # limit of 20. The clock is read inside the admission, so it shows whether the lock is held.
    held = []
    limiter = Limiter(2, 3600.0, lambda: held.append(limiter._lock.locked()) or 0.0)
    for client in ("a", "a", "b"):
        limiter.admit(client)
    with pytest.raises(Limited):
        limiter.admit("a")
    assert held == [True] * 4


def test_a_client_none_of_whose_admissions_is_still_in_the_hour_is_forgotten():
    clock = Clock(0.0)
    limiter = Limiter(1, 3600.0, clock)
    for n in range(100):
        limiter.admit(f"client {n}")
    clock.now = 3600.0
    limiter.admit("another")
    # Each of the hundred left its hour at 3,600 s, so only the client admitted then is kept.
    assert list(limiter._admitted) == ["another"]


def test_an_admission_reads_its_own_clients_history_and_the_longest_idle_clients_alone(
    monkeypatch,
):
    read = []

    class Watched(deque):
        """A client's admissions, noting each read of one of them."""

        def __getitem__(self, at):
            read.append(id(self))
            return super().__getitem__(at)

    monkeypatch.setattr(budget, "deque", Watched)
    clock = Clock(0.0)
    limiter = Limiter(2, 3600.0, clock)
    for n in range(100):
        clock.now = float(n)
        limiter.admit(f"client {n}")
    read.clear()
    clock.now = 100.0
    limiter.admit("client 50")
    # Every client is still in its hour, so beside its own history the admission reads only the
    # newest admission of the client admitted longest ago, which shows that none has left it.
    held = limiter._admitted
    assert read == [id(held["client 0"]), id(held["client 50"])]


def test_a_limit_of_zero_refuses_every_request_with_the_whole_window_to_wait():
    limiter = Limiter(0, 3600.0, Clock(0.0))
    with pytest.raises(Limited) as refused:
        limiter.admit("a")
    assert refused.value.retry_after == 3600
    # A refusal is not an admission, so nothing is kept for the client.
    assert list(limiter._admitted) == []


@pytest.mark.parametrize("usd", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
def test_a_stage_whose_ceiling_is_not_finite_is_refused_as_one_with_none_is(usd):
    tab, cap = tabbed(0.15)
    with pytest.raises(Exhausted):
        with tab.stage(usd):
            pass
    # Nothing is held or charged, and the day still admits.
    assert (tab.usd, cap.spent()) == (0.0, 0.0)
    cap.admit()


@pytest.mark.parametrize(
    "cost", [math.nan, math.inf, -math.inf, -0.01], ids=["nan", "inf", "-inf", "negative"]
)
def test_a_stage_reporting_a_cost_not_finite_or_below_zero_is_charged_its_ceiling(cost):
    tab, cap = tabbed()
    with tab.stage(0.02) as paid:
        paid(cost)
    # As a stage that reports no cost is: its ceiling of $0.02.
    assert (tab.usd, cap.spent()) == (0.02, 0.02)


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
