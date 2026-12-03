"""Tests for multi-judge reconstruction scoring."""

import threading

import pytest
from unittest.mock import MagicMock

from ai_professor.models.schemas import (
    PlausibleIdea,
    ReconstructionHypothesisVerdict,
    ReconstructionJudgeVerdict,
    ReconstructionResult,
)
from ai_professor.llm.openrouter import OpenRouterError
from ai_professor.pipeline.reference_pipeline import (
    judge_reconstruction_with_judges,
    run_step_a,
)


def _idea(title: str) -> PlausibleIdea:
    return PlausibleIdea(
        title=title,
        summary=title,
        problem_gap="gap",
        proposed_approach="approach",
        expected_contribution="contrib",
        plausibility="high",
    )


def _verdict(judge_model_id: str, *, matched: bool = True) -> ReconstructionJudgeVerdict:
    return ReconstructionJudgeVerdict(
        judge_slot="judge",
        judge_model_id=judge_model_id,
        verdict="match" if matched else "no_match",
        matched_hypothesis_id="hypothesis-1" if matched else None,
        hypothesis_verdicts=[
            ReconstructionHypothesisVerdict(
                hypothesis_id="hypothesis-1",
                matched=matched,
            )
        ],
    )


def test_judge_reconstruction_with_judges_collects_all_verdicts() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    llm = MagicMock()
    mock_judge = MagicMock()
    mock_judge.judge.side_effect = [
        _verdict("judge/a", matched=True),
        _verdict("judge/b", matched=False),
    ]

    from ai_professor.pipeline import reference_pipeline as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = MagicMock(return_value=mock_judge)
    try:
        case = judge_reconstruction_with_judges(
            "Seed title",
            "Seed abstract",
            reconstruction,
            llm=llm,
            judge_model_ids=["judge/a", "judge/b"],
            proposer_slot="gpt",
            proposer_model_id="openai/gpt",
        )
    finally:
        module.ReconstructionJudge = original

    assert mock_judge.judge.call_args_list[0].args[:2] == ("Seed title", "Seed abstract")

    assert len(case.verdicts) == 2
    assert case.verdicts[0].judge_model_id == "judge/a"
    assert case.verdicts[1].judge_model_id == "judge/b"
    assert case.match_rate == pytest.approx(0.5)
    assert case.match_count == 0


def test_judge_reconstruction_with_judges_skips_self_judge() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    llm = MagicMock()
    mock_judge = MagicMock()
    mock_judge.judge.return_value = _verdict("judge/b", matched=True)

    from ai_professor.pipeline import reference_pipeline as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = MagicMock(return_value=mock_judge)
    try:
        case = judge_reconstruction_with_judges(
            "Seed title",
            "Seed abstract",
            reconstruction,
            llm=llm,
            judge_model_ids=["openai/gpt", "judge/b"],
            proposer_slot="gpt",
            proposer_model_id="openai/gpt",
        )
    finally:
        module.ReconstructionJudge = original

    assert mock_judge.judge.call_count == 1
    assert len(case.verdicts) == 1
    assert case.verdicts[0].judge_model_id == "judge/b"
    assert case.match_rate == 1.0
    assert case.match_count == 1


def test_judge_reconstruction_with_judges_uses_next_judge_when_primary_is_self() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    llm = MagicMock()
    mock_judge = MagicMock()
    mock_judge.judge.return_value = _verdict("judge/b", matched=False)

    from ai_professor.pipeline import reference_pipeline as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = MagicMock(return_value=mock_judge)
    try:
        case = judge_reconstruction_with_judges(
            "Seed title",
            "Seed abstract",
            reconstruction,
            llm=llm,
            judge_model_ids=["openai/gpt", "judge/b"],
            proposer_slot="gpt",
            proposer_model_id="openai/gpt",
        )
    finally:
        module.ReconstructionJudge = original

    assert case.match_rate == 0.0
    assert case.match_count == 0


def test_judges_run_concurrently_but_preserve_result_and_audit_order() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    barrier = threading.Barrier(2, timeout=2)
    audit_events: list[tuple[str, dict]] = []

    class ConcurrentJudge:
        def __init__(self, _llm, model_id: str, *, slot: str = "judge") -> None:
            self.model_id = model_id
            self.slot = slot

        def judge(self, *_args) -> ReconstructionJudgeVerdict:
            barrier.wait()
            verdict = _verdict(self.model_id, matched=self.model_id == "judge/a")
            return verdict.model_copy(update={"judge_slot": self.slot})

    from ai_professor.pipeline import reference_pipeline as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = ConcurrentJudge
    try:
        case = judge_reconstruction_with_judges(
            "Seed title",
            "Seed abstract",
            reconstruction,
            llm=MagicMock(),
            judge_model_ids=["judge/a", "judge/b"],
            proposer_slot="gpt",
            proposer_model_id="openai/gpt",
            judge_concurrency=2,
            audit=lambda event, payload: audit_events.append((event, payload)),
        )
    finally:
        module.ReconstructionJudge = original

    assert [verdict.judge_model_id for verdict in case.verdicts] == ["judge/a", "judge/b"]
    assert [payload["judge_model_id"] for _, payload in audit_events] == [
        "judge/a",
        "judge/b",
    ]


def test_run_step_a_treats_empty_content_as_no_match() -> None:
    audit_events: list[tuple[str, dict]] = []

    class RefusingReconstructor:
        def __init__(self, _llm, _model_id, *, slot: str = "") -> None:
            pass

        def generate_hypotheses(self, _context):
            raise OpenRouterError(
                "OpenRouter returned empty content for model anthropic/claude-opus-4.8"
            )

    from ai_professor.pipeline import reference_pipeline as module

    original = module.IdeaReconstructor
    module.IdeaReconstructor = RefusingReconstructor
    try:
        reconstruction = run_step_a(
            MagicMock(),
            llm=MagicMock(),
            model_id="anthropic/claude-opus-4.8",
            proposer_slot="opus",
            audit=lambda event, payload: audit_events.append((event, payload)),
        )
    finally:
        module.IdeaReconstructor = original

    assert reconstruction.hypotheses == []
    assert reconstruction.selected_proxy is None

    event, payload = audit_events[-1]
    assert event == "hypotheses_generated"
    assert payload["hypothesis_count"] == 0
    assert payload["proposer_unavailable"] is True

    case = judge_reconstruction_with_judges(
        "Seed title",
        "Seed abstract",
        reconstruction,
        llm=MagicMock(),
        judge_model_ids=["judge/a", "judge/b"],
        proposer_slot="opus",
        proposer_model_id="anthropic/claude-opus-4.8",
    )
    assert case.match_rate == 0.0
    assert case.match_count == 0
    assert all(verdict.verdict == "no_match" for verdict in case.verdicts)


def test_run_step_a_treats_empty_hypotheses_value_error_as_no_match() -> None:
    audit_events: list[tuple[str, dict]] = []

    class EmptyHypothesesReconstructor:
        def __init__(self, _llm, _model_id, *, slot: str = "") -> None:
            pass

        def generate_hypotheses(self, _context):
            raise ValueError("Reconstructor returned no hypotheses")

    from ai_professor.pipeline import reference_pipeline as module

    original = module.IdeaReconstructor
    module.IdeaReconstructor = EmptyHypothesesReconstructor
    try:
        reconstruction = run_step_a(
            MagicMock(),
            llm=MagicMock(),
            model_id="anthropic/claude-opus-4.8",
            proposer_slot="opus",
            audit=lambda event, payload: audit_events.append((event, payload)),
        )
    finally:
        module.IdeaReconstructor = original

    assert reconstruction.hypotheses == []
    assert reconstruction.selected_proxy is None
    event, payload = audit_events[-1]
    assert event == "hypotheses_generated"
    assert payload["hypothesis_count"] == 0
    assert payload["proposer_unavailable"] is True
    assert "no hypotheses" in str(payload.get("error") or "")


def test_judge_reconstruction_skips_judge_on_content_filter() -> None:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    audit_events: list[tuple[str, dict]] = []

    class FlakyJudge:
        def __init__(self, _llm, model_id: str, *, slot: str = "judge") -> None:
            self.model_id = model_id
            self.slot = slot

        def judge(self, *_args) -> ReconstructionJudgeVerdict:
            if self.model_id == "judge/a":
                from ai_professor.agents.reconstruction_judge import JudgeModelSkipped

                raise JudgeModelSkipped(
                    "OpenRouter returned empty content finish_reason='content_filter'"
                )
            return _verdict(self.model_id, matched=True).model_copy(
                update={"judge_slot": self.slot}
            )

    from ai_professor.pipeline import reference_pipeline as module

    original = module.ReconstructionJudge
    module.ReconstructionJudge = FlakyJudge
    try:
        case = judge_reconstruction_with_judges(
            "Seed title",
            "Seed abstract",
            reconstruction,
            llm=MagicMock(),
            judge_model_ids=["judge/a", "judge/b"],
            proposer_slot="gpt",
            proposer_model_id="openai/gpt",
            audit=lambda event, payload: audit_events.append((event, payload)),
        )
    finally:
        module.ReconstructionJudge = original

    assert [v.judge_model_id for v in case.verdicts] == ["judge/b"]
    assert case.match_rate == 1.0
    assert any(event == "reconstruction_judge_skipped" for event, _ in audit_events)
    skipped = next(p for e, p in audit_events if e == "reconstruction_judge_skipped")
    assert skipped["judge_model_id"] == "judge/a"


def test_extract_ground_truth_skips_filtered_judge_and_uses_next() -> None:
    from ai_professor.models.schemas import PaperRecord, ReferenceContext
    from ai_professor.pipeline.reference_pipeline import extract_ground_truth

    context = ReferenceContext(
        target_paper=PaperRecord(
            paper_id="p1",
            title="Seed",
            abstract="Abstract about vaccines",
            source="test",
        )
    )
    audit_events: list[tuple[str, dict]] = []
    calls: list[str] = []

    class FlakyExtractor:
        def __init__(self, _llm, model_id: str) -> None:
            self.model_id = model_id

        def extract(self, _paper):
            calls.append(self.model_id)
            if self.model_id == "judge/a":
                raise OpenRouterError(
                    "OpenRouter returned empty content for model judge/a: "
                    "finish_reason='content_filter'"
                )
            from ai_professor.models.schemas import ResearchIdea

            return ResearchIdea(
                title="ok",
                summary="ok",
                problem_gap="gap",
                proposed_approach="approach",
                expected_contribution="contrib",
            )

    from ai_professor.pipeline import reference_pipeline as module

    original = module.GroundTruthExtractor
    module.GroundTruthExtractor = FlakyExtractor
    try:
        idea = extract_ground_truth(
            context,
            llm=MagicMock(),
            model_ids=["judge/a", "judge/b"],
            audit=lambda event, payload: audit_events.append((event, payload)),
        )
    finally:
        module.GroundTruthExtractor = original

    assert calls == ["judge/a", "judge/b"]
    assert idea.title == "ok"
    assert any(e == "ground_truth_model_skipped" for e, _ in audit_events)
    assert any(e == "ground_truth_extracted" for e, _ in audit_events)
