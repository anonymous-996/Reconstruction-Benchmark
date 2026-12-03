"""Tests for Swiss tournament pairing and impartial judging."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ai_professor.models.enums import ImportanceLevel
from ai_professor.models.schemas import (
    HindsightAssessment,
    IdeaSessionResult,
    ResearchIdea,
    TournamentBallot,
    TournamentMatchResult,
)
from ai_professor.pipeline.tournament import (
    SwissTournament,
    annotate_ballot_position_bias,
    compute_debiased_match_points,
    compute_match_points,
    has_judge_position_bias_in_matches,
    judge_has_position_bias,
    judge_position_bias_by_judge,
    match_judges,
    swiss_pairings,
    swiss_round_count,
    tiebreak_by_importance,
)


def _idea(title: str) -> ResearchIdea:
    return ResearchIdea(
        title=title,
        summary="summary",
        problem_gap="gap",
        proposed_approach="approach",
        expected_contribution="contribution",
    )


def _session(
    *,
    session_id: str,
    proposer: str,
    importance: ImportanceLevel = ImportanceLevel.MEDIUM,
) -> IdeaSessionResult:
    return IdeaSessionResult(
        session_id=session_id,
        proposer=proposer,
        reviewers=["r1", "r2", "r3"],
        seed_paper_id="seed-1",
        initial_idea=_idea(f"{proposer} initial"),
        final_idea=_idea(f"{proposer} final"),
        rounds=[],
        gate_ballots=[],
        passed_gate=True,
        aggregate_importance=importance,
    )


class _FakeSearch:
    def find_importance_evidence(self, _domain_text: str) -> list:
        return []


class _FakeLLM:
    def __init__(self, winners: list[str]) -> None:
        self._winners = winners
        self._calls: list[tuple[str, str]] = []

    def chat_json(self, _model_id: str, _system: str, _prompt: str, *, stream_meta=None, **kwargs):
        judge_slot = stream_meta["model"] if stream_meta else "unknown"
        label = stream_meta.get("label", "") if stream_meta else ""
        order = "B/A" if "B/A" in label else "A/B"
        self._calls.append((judge_slot, order))
        winner = self._winners[len(self._calls) - 1]
        return {"winner": winner, "rationale": f"{judge_slot} picked {winner}"}


def test_match_judges_recuses_both_proposers() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    model_registry = {
        "gemini": "google/gemini",
        "gpt": "openai/gpt",
        "claude": "anthropic/claude",
        "deepseek": "deepseek/model",
    }
    assert match_judges(candidate_a, candidate_b, model_registry) == ["deepseek", "gpt"]


def test_match_judges_uses_all_eligible_when_more_than_four_participants() -> None:
    candidate_a = _session(session_id="sess-a", proposer="claude-opus-4-8")
    candidate_b = _session(session_id="sess-b", proposer="gemini-3-1-pro-preview")
    model_registry = {
        "claude-opus-4-8": "anthropic/claude-opus-4.8",
        "gemini-3-1-pro-preview": "google/gemini-3.1-pro-preview",
        "deepseek-v4-pro": "deepseek/deepseek-v4-pro",
        "gpt-5-5": "openai/gpt-5.5",
        "kimi-k2-5": "moonshotai/kimi-k2.5",
    }
    assert match_judges(candidate_a, candidate_b, model_registry) == [
        "deepseek-v4-pro",
        "gpt-5-5",
        "kimi-k2-5",
    ]


def test_each_judge_ballots_twice_with_swapped_order() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    llm = _FakeLLM(["A", "B", "A", "B"])
    tournament = SwissTournament(llm, _FakeSearch())
    model_registry = {
        "gemini": "google/gemini",
        "gpt": "openai/gpt",
        "claude": "anthropic/claude",
        "deepseek": "deepseek/model",
    }

    match = tournament._judge_match(
        candidate_a,
        candidate_b,
        model_registry=model_registry,
        round_index=1,
    )

    assert len(match.ballots) == 4
    assert llm._calls == [
        ("deepseek", "A/B"),
        ("deepseek", "B/A"),
        ("gpt", "A/B"),
        ("gpt", "B/A"),
    ]
    assert match.match_points == {"sess-a": 2.0, "sess-b": 0.0}
    assert match.winner_session_id == "sess-a"


def test_compute_match_points_divides_vote_count_by_two() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    ballots = [
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-a",
            rationale="a",
            presentation_order="A/B",
        ),
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-b",
            rationale="b",
            presentation_order="B/A",
        ),
        TournamentBallot(
            judge="gpt",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-a",
            rationale="c",
            presentation_order="A/B",
        ),
        TournamentBallot(
            judge="gpt",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-a",
            rationale="d",
            presentation_order="B/A",
        ),
    ]
    points, winner, is_draw = compute_match_points(candidate_a, candidate_b, ballots)
    assert points == {"sess-a": 1.5, "sess-b": 0.5}
    assert winner == "sess-a"
    assert is_draw is False


def test_judge_position_bias_when_verdicts_disagree() -> None:
    ballots = [
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-a",
            rationale="a",
            presentation_order="A/B",
        ),
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-b",
            rationale="b",
            presentation_order="B/A",
        ),
    ]
    assert judge_has_position_bias(ballots)


def test_judge_position_bias_when_always_picking_second_presented() -> None:
    ballots = [
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-b",
            rationale="a",
            presentation_order="A/B",
        ),
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-a",
            rationale="b",
            presentation_order="B/A",
        ),
    ]
    assert judge_has_position_bias(ballots)


def test_judge_position_bias_not_flagged_when_preference_is_consistent() -> None:
    ballots = [
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-a",
            rationale="a",
            presentation_order="A/B",
        ),
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-a",
            rationale="b",
            presentation_order="B/A",
        ),
    ]
    assert not judge_has_position_bias(ballots)


def test_judge_position_bias_not_flagged_for_consistent_second_choice() -> None:
    ballots = [
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-b",
            rationale="a",
            presentation_order="A/B",
        ),
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-b",
            rationale="b",
            presentation_order="B/A",
        ),
    ]
    assert not judge_has_position_bias(ballots)


def test_has_judge_position_bias_in_matches() -> None:
    biased_match = TournamentMatchResult(
        candidate_a_session_id="sess-a",
        candidate_b_session_id="sess-b",
        winner_session_id="sess-a",
        rationale="done",
        ballots=[
            TournamentBallot(
                judge="deepseek",
                candidate_a_session_id="sess-a",
                candidate_b_session_id="sess-b",
                winner_session_id="sess-a",
                rationale="a",
                presentation_order="A/B",
            ),
            TournamentBallot(
                judge="deepseek",
                candidate_a_session_id="sess-b",
                candidate_b_session_id="sess-a",
                winner_session_id="sess-b",
                rationale="b",
                presentation_order="B/A",
            ),
        ],
    )
    clean_match = TournamentMatchResult(
        candidate_a_session_id="sess-c",
        candidate_b_session_id="sess-d",
        winner_session_id="sess-c",
        rationale="done",
        ballots=[
            TournamentBallot(
                judge="gpt",
                candidate_a_session_id="sess-c",
                candidate_b_session_id="sess-d",
                winner_session_id="sess-c",
                rationale="a",
                presentation_order="A/B",
            ),
            TournamentBallot(
                judge="gpt",
                candidate_a_session_id="sess-d",
                candidate_b_session_id="sess-c",
                winner_session_id="sess-c",
                rationale="b",
                presentation_order="B/A",
            ),
        ],
    )
    assert judge_position_bias_by_judge(biased_match)["deepseek"] is True
    assert judge_position_bias_by_judge(clean_match)["gpt"] is False
    assert has_judge_position_bias_in_matches([clean_match]) is False
    assert has_judge_position_bias_in_matches([biased_match]) is True
    assert has_judge_position_bias_in_matches([clean_match, biased_match]) is True


def test_annotate_ballot_position_bias_flags_both_ballots_for_biased_judge() -> None:
    ballots = [
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-a",
            rationale="a",
            presentation_order="A/B",
        ),
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-b",
            rationale="b",
            presentation_order="B/A",
        ),
        TournamentBallot(
            judge="gpt",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-a",
            rationale="c",
            presentation_order="A/B",
        ),
        TournamentBallot(
            judge="gpt",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-a",
            rationale="d",
            presentation_order="B/A",
        ),
    ]
    annotated = annotate_ballot_position_bias(ballots)
    assert [ballot.position_bias for ballot in annotated] == [True, True, False, False]


def test_judge_match_marks_position_bias_on_ballots() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    llm = _FakeLLM(["A", "A", "A", "B"])
    tournament = SwissTournament(llm, _FakeSearch())
    model_registry = {
        "gemini": "google/gemini",
        "gpt": "openai/gpt",
        "claude": "anthropic/claude",
        "deepseek": "deepseek/model",
    }

    match = tournament._judge_match(
        candidate_a,
        candidate_b,
        model_registry=model_registry,
        round_index=1,
    )

    deepseek_ballots = [ballot for ballot in match.ballots if ballot.judge == "deepseek"]
    gpt_ballots = [ballot for ballot in match.ballots if ballot.judge == "gpt"]
    assert all(ballot.position_bias for ballot in deepseek_ballots)
    assert not any(ballot.position_bias for ballot in gpt_ballots)
    assert match.match_points == {"sess-a": 1.5, "sess-b": 0.5}
    assert match.debias_match_points == {"sess-a": 1.0, "sess-b": 0.0}


def test_compute_debiased_match_points_subtracts_biased_judge_contribution() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    ballots = annotate_ballot_position_bias(
        [
            TournamentBallot(
                judge="deepseek",
                candidate_a_session_id="sess-a",
                candidate_b_session_id="sess-b",
                winner_session_id="sess-a",
                rationale="a",
                presentation_order="A/B",
            ),
            TournamentBallot(
                judge="deepseek",
                candidate_a_session_id="sess-b",
                candidate_b_session_id="sess-a",
                winner_session_id="sess-b",
                rationale="b",
                presentation_order="B/A",
            ),
            TournamentBallot(
                judge="gpt",
                candidate_a_session_id="sess-a",
                candidate_b_session_id="sess-b",
                winner_session_id="sess-a",
                rationale="c",
                presentation_order="A/B",
            ),
            TournamentBallot(
                judge="gpt",
                candidate_a_session_id="sess-b",
                candidate_b_session_id="sess-a",
                winner_session_id="sess-a",
                rationale="d",
                presentation_order="B/A",
            ),
        ]
    )
    match_points, _, _ = compute_match_points(candidate_a, candidate_b, ballots)
    assert match_points == {"sess-a": 1.5, "sess-b": 0.5}
    assert compute_debiased_match_points(candidate_a, candidate_b, ballots, match_points) == {
        "sess-a": 1.0,
        "sess-b": 0.0,
    }


def test_even_split_is_draw_with_one_point_each() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    ballots = [
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-a",
            rationale="a",
        ),
        TournamentBallot(
            judge="deepseek",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-b",
            rationale="b",
        ),
        TournamentBallot(
            judge="gpt",
            candidate_a_session_id="sess-a",
            candidate_b_session_id="sess-b",
            winner_session_id="sess-b",
            rationale="c",
        ),
        TournamentBallot(
            judge="gpt",
            candidate_a_session_id="sess-b",
            candidate_b_session_id="sess-a",
            winner_session_id="sess-a",
            rationale="d",
        ),
    ]
    points, winner, is_draw = compute_match_points(candidate_a, candidate_b, ballots)
    assert points == {"sess-a": 1.0, "sess-b": 1.0}
    assert winner is None
    assert is_draw is True


def test_swiss_pairings_groups_similar_scores_after_round_one() -> None:
    candidates = [
        _session(session_id="a", proposer="gemini"),
        _session(session_id="b", proposer="gpt"),
        _session(session_id="c", proposer="claude"),
        _session(session_id="d", proposer="deepseek"),
    ]
    scores = {"a": 2.0, "b": 2.0, "c": 0.0, "d": 0.0}
    played = {frozenset({"a", "b"}), frozenset({"c", "d"})}

    pairs = swiss_pairings(candidates, scores, played, round_index=1)
    pair_ids = [
        frozenset({left.session_id, right.session_id}) if right else frozenset({left.session_id})
        for left, right in pairs
    ]

    assert frozenset({"a", "b"}) in pair_ids
    assert frozenset({"c", "d"}) in pair_ids


def test_swiss_round_count_for_four_candidates() -> None:
    assert swiss_round_count(4) == 3


def test_swiss_tournament_picks_highest_debias_score_winner() -> None:
    candidates = [
        _session(session_id="a", proposer="gemini", importance=ImportanceLevel.LOW),
        _session(session_id="b", proposer="gpt", importance=ImportanceLevel.HIGH),
    ]
    tournament = SwissTournament(_FakeLLM([]), _FakeSearch())
    regular_scores = {"a": 2.0, "b": 1.0}
    debias_scores = {"a": 1.0, "b": 2.0}
    assert tournament._pick_overall_winner(candidates, regular_scores) == "a"
    assert tournament._pick_overall_winner(candidates, debias_scores) == "b"


def test_tournament_started_event_emitted() -> None:
    candidates = [
        _session(session_id="a", proposer="gemini"),
        _session(session_id="b", proposer="claude"),
    ]
    audit_events: list[tuple[str, dict]] = []

    def audit(event_type: str, payload: dict) -> None:
        audit_events.append((event_type, payload))

    tournament = SwissTournament(_FakeLLM(["A", "A", "A", "A"]), _FakeSearch(), audit=audit)
    model_registry = {
        "gemini": "google/gemini",
        "gpt": "openai/gpt",
        "claude": "anthropic/claude",
        "deepseek": "deepseek/model",
    }

    tournament.run(candidates, model_registry=model_registry)

    started = [event for event in audit_events if event[0] == "tournament_started"]
    assert len(started) == 1
    assert started[0][1]["candidate_count"] == 2
    assert started[0][1]["round_count"] == 1
    assert len(started[0][1]["candidates"]) == 2


def test_tiebreak_by_importance_prefers_higher_level() -> None:
    high = _session(session_id="high", proposer="gpt", importance=ImportanceLevel.HIGH)
    low = _session(session_id="low", proposer="claude", importance=ImportanceLevel.LOW)
    assert tiebreak_by_importance(high, low).session_id == "high"


def test_build_prompt_includes_hindsight_when_enabled() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    candidate_a = candidate_a.model_copy(
        update={
            "hindsight": HindsightAssessment(score=0.75, match_count=2, top_matches=[]),
        }
    )
    candidate_b = candidate_b.model_copy(
        update={"hindsight": HindsightAssessment(score=0.0, match_count=0, top_matches=[])}
    )
    tournament = SwissTournament(llm=MagicMock(), search=MagicMock())
    prompt = tournament._build_prompt(
        candidate_a,
        candidate_b,
        [],
        use_hindsight=True,
    )
    assert "HindSight future-impact assessment" in prompt
    assert "0.750" in prompt
    assert "may over-weight novelty" in prompt
    assert "Do not favor an idea mainly because it sounds more novel" in prompt


def test_build_prompt_reconstruction_mode_uses_reference_block_only() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    tournament = SwissTournament(
        llm=MagicMock(),
        search=None,
        reconstruction_mode=True,
        reference_block="[ref-001] Example paper",
    )
    prompt = tournament._build_prompt(candidate_a, candidate_b, [])
    assert "[ref-001] Example paper" in prompt
    assert "Anonymous reference corpus" in prompt
    assert "Search evidence" not in prompt
    assert tournament._match_evidence(candidate_a, candidate_b) == []


class _FlakyLLM:
    def __init__(self, outcomes: list[Exception | dict]) -> None:
        self._outcomes = outcomes
        self._calls = 0

    def chat_json(self, *_args, max_attempts: int = 3, **_kwargs):
        attempts = max(1, max_attempts)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            outcome = self._outcomes[min(self._calls, len(self._outcomes) - 1)]
            self._calls += 1
            if isinstance(outcome, Exception):
                last_exc = outcome
                continue
            return outcome
        if last_exc is not None:
            raise last_exc
        raise ValueError("LLM JSON response is empty")


class _FailingLLM:
    def chat_json(self, *_args, max_attempts: int = 3, **_kwargs):
        del max_attempts
        raise ValueError("Expecting value: line 187 column 1 (char 1023)")


def test_request_ballot_retries_until_json_succeeds() -> None:
    candidate_a = _session(session_id="sess-a", proposer="gemini")
    candidate_b = _session(session_id="sess-b", proposer="claude")
    llm = _FlakyLLM(
        [
            ValueError("bad json"),
            ValueError("still bad"),
            {"winner": "A", "rationale": "recovered"},
        ]
    )
    tournament = SwissTournament(llm, _FakeSearch())
    ballot = tournament._request_ballot(
        candidate_a,
        candidate_b,
        judge_slot="gpt",
        model_registry={"gpt": "openai/gpt"},
        evidence=[],
    )
    assert ballot.winner_session_id == "sess-a"
    assert ballot.rationale == "recovered"
    assert llm._calls == 3


def test_request_ballot_raises_after_retries_fail() -> None:
    candidate_a = _session(
        session_id="sess-a",
        proposer="gemini",
        importance=ImportanceLevel.LOW,
    )
    candidate_b = _session(
        session_id="sess-b",
        proposer="claude",
        importance=ImportanceLevel.HIGH,
    )
    tournament = SwissTournament(_FailingLLM(), _FakeSearch())
    with pytest.raises(ValueError, match="failed after 3 JSON attempts"):
        tournament._request_ballot(
            candidate_a,
            candidate_b,
            judge_slot="gpt",
            model_registry={"gpt": "openai/gpt"},
            evidence=[],
        )
