"""Tests for appending idea models to reconstruction benchmarks."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ai_professor.evaluation.reconstruction_benchmark import aggregate_benchmark_summary
from ai_professor.models.schemas import (
    PaperRecord,
    PlausibleIdea,
    PipelineResult,
    ReconstructionBenchmarkCase,
    ReconstructionHypothesisVerdict,
    ReconstructionJudgeVerdict,
    ReconstructionResult,
    ReferenceContext,
    ReferenceEntry,
    ResearchIdea,
)
from ai_professor.pipeline.benchmark_repropose import (
    allocate_proposer_slot,
    append_proposer_to_results,
    existing_proposer_model_ids,
    hydrate_results_with_audit_references,
    reference_context_from_audit_payload,
    resolve_reference_context_for_result,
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


def _stored_context() -> ReferenceContext:
    return ReferenceContext(
        target_paper=PaperRecord(
            paper_id="paper-1",
            title="Paper title",
            abstract="Paper abstract",
            source="seed",
        ),
        references=[
            ReferenceEntry(
                raw="Ref A",
                anonymous_id="ref-001",
                resolved=PaperRecord(
                    paper_id="ref-a",
                    title="Ref A",
                    abstract="Abstract A",
                    published="2020-01-01",
                    source="audit",
                ),
            ),
            ReferenceEntry(
                raw="Ref B",
                anonymous_id="ref-002",
                resolved=PaperRecord(
                    paper_id="ref-b",
                    title="Ref B",
                    abstract="Abstract B",
                    published="2021-01-01",
                    source="audit",
                ),
            ),
            ReferenceEntry(
                raw="Ref C",
                anonymous_id="ref-003",
                resolved=PaperRecord(
                    paper_id="ref-c",
                    title="Ref C",
                    abstract="Abstract C",
                    published="2022-01-01",
                    source="audit",
                ),
            ),
        ],
        step_a_cutoff="2024-01-01",
    )


def _sample_result(*, with_context: bool = True) -> PipelineResult:
    reconstruction = ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A"))
    case = ReconstructionBenchmarkCase(
        proposer="gpt",
        proposer_model_id="openai/gpt",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a")],
    )
    return PipelineResult(
        run_id="run-1",
        seed_query="Paper title",
        seed_paper_id="paper-1",
        seed_paper_title="Paper title",
        seed_paper_abstract="Paper abstract",
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
        participants={"gpt": "openai/gpt"},
        reference_count=3,
        reference_context=_stored_context() if with_context else None,
        benchmark_ground_truth=ResearchIdea(
            title="GT",
            summary="summary",
            problem_gap="gap",
            proposed_approach="approach",
            expected_contribution="contrib",
        ),
        benchmark_cases=[case],
        benchmark_summary=aggregate_benchmark_summary(
            [case],
            judge_model_ids=["judge/a"],
            total_papers=1,
        ),
    )


def test_allocate_proposer_slot_avoids_collisions() -> None:
    assert allocate_proposer_slot("openai/gpt", set()) == "gpt"
    assert allocate_proposer_slot("openai/gpt", {"gpt"}) == "gpt-2"


def test_existing_proposer_model_ids_from_cases_and_participants() -> None:
    result = _sample_result()
    assert existing_proposer_model_ids([result]) == ["openai/gpt"]


def test_append_proposer_reuses_stored_reference_context() -> None:
    result = _sample_result(with_context=True)
    llm = MagicMock()
    reconstruction = ReconstructionResult(hypotheses=[_idea("B")], selected_proxy=_idea("B"))
    new_case = ReconstructionBenchmarkCase(
        proposer="claude",
        proposer_model_id="anthropic/claude",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a", matched=False)],
        match_rate=0.0,
        match_count=0,
    )

    with (
        patch(
            "ai_professor.pipeline.benchmark_repropose.build_reference_context",
        ) as build_refs,
        patch(
            "ai_professor.pipeline.benchmark_repropose.run_step_a",
            return_value=reconstruction,
        ) as run_step_a,
        patch(
            "ai_professor.pipeline.benchmark_repropose.judge_reconstruction_with_judges",
            return_value=new_case,
        ) as judge_fn,
    ):
        updated, generated_count = append_proposer_to_results(
            [result],
            proposer_model_id="anthropic/claude",
            llm=llm,
            judge_model_ids=["judge/a"],
        )

    assert generated_count == 1
    build_refs.assert_not_called()
    run_step_a.assert_called_once()
    used_context = run_step_a.call_args.args[0]
    assert used_context is result.reference_context
    assert len(used_context.references) == 3
    judge_fn.assert_called_once()
    assert len(updated[0].benchmark_cases) == 2
    assert updated[0].participants["claude"] == "anthropic/claude"
    summary = updated[0].benchmark_summary
    assert summary is not None
    assert {item.proposer_model_id for item in summary.per_model} == {
        "openai/gpt",
        "anthropic/claude",
    }


def test_resolve_reference_context_falls_back_to_rebuild_when_missing() -> None:
    result = _sample_result(with_context=False)
    fake = _stored_context()
    with patch(
        "ai_professor.pipeline.benchmark_repropose.build_reference_context",
        return_value=fake,
    ) as build_refs:
        resolved = resolve_reference_context_for_result(result, settings=MagicMock())
    build_refs.assert_called_once()
    assert resolved is fake


def test_reference_context_from_audit_payload() -> None:
    payload = {
        "seed_paper_id": "doi:10.1/abc",
        "seed_paper_title": "Chaos paper",
        "step_a_cutoff": "2024-12-31",
        "visible_references": [
            {
                "anonymous_id": "ref-001",
                "title": "A",
                "abstract": "aa",
                "published": "2020-01-01",
                "paper_id": "a",
                "url": None,
            },
            {
                "anonymous_id": "ref-002",
                "title": "B",
                "abstract": "bb",
                "published": "2021-01-01",
                "paper_id": "b",
                "url": None,
            },
            {
                "anonymous_id": "ref-003",
                "title": "C",
                "abstract": "cc",
                "published": "2022-01-01",
                "paper_id": "c",
                "url": None,
            },
        ],
    }
    context = reference_context_from_audit_payload(
        payload,
        seed_paper_abstract="seed abstract",
    )
    assert context is not None
    assert context.target_paper is not None
    assert context.target_paper.abstract == "seed abstract"
    assert len(context.references) == 3
    assert context.step_a_cutoff == "2024-12-31"


def test_hydrate_results_with_audit_references(tmp_path: Path) -> None:
    result = _sample_result(with_context=False)
    audit_path = tmp_path / "audit.jsonl"
    event = {
        "event_type": "references_resolved",
        "payload": {
            "seed_paper_id": "paper-1",
            "seed_paper_title": "Paper title",
            "seed_paper_ref": "Paper title",
            "step_a_cutoff": "2024-01-01",
            "visible_references": [
                {
                    "anonymous_id": f"ref-{index:03d}",
                    "title": f"Ref {index}",
                    "abstract": f"abs {index}",
                    "published": "2020-01-01",
                    "paper_id": f"id-{index}",
                    "url": None,
                }
                for index in range(1, 4)
            ],
        },
    }
    audit_path.write_text(json.dumps(event) + "\n", encoding="utf-8")

    hydrate_results_with_audit_references([result], audit_path)
    assert result.reference_context is not None
    assert len(result.reference_context.references) == 3
    assert result.reference_context.target_paper is not None
    assert result.reference_context.target_paper.abstract == "Paper abstract"


def test_append_proposer_rejects_duplicate_model() -> None:
    result = _sample_result()
    with pytest.raises(ValueError, match="already applied"):
        append_proposer_to_results(
            [result],
            proposer_model_id="openai/gpt",
            llm=MagicMock(),
            judge_model_ids=["judge/a"],
        )


def test_append_proposer_resumes_partial_coverage() -> None:
    done = _sample_result()
    done.benchmark_cases.append(
        ReconstructionBenchmarkCase(
            proposer="claude",
            proposer_model_id="anthropic/claude",
            reconstruction=ReconstructionResult(hypotheses=[_idea("C")], selected_proxy=_idea("C")),
            verdicts=[_verdict("judge/a", matched=True)],
        )
    )
    done.participants = {**(done.participants or {}), "claude": "anthropic/claude"}
    pending = _sample_result()
    pending.seed_paper_id = "paper-2"
    pending.seed_paper_title = "Paper 2"
    pending.seed_query = "Paper 2"
    pending.reference_context = _stored_context()
    pending.reference_context.target_paper = PaperRecord(
        paper_id="paper-2",
        title="Paper 2",
        abstract="Paper 2 abstract",
        source="seed",
    )
    reconstruction = ReconstructionResult(hypotheses=[_idea("B")], selected_proxy=_idea("B"))
    new_case = ReconstructionBenchmarkCase(
        proposer="claude",
        proposer_model_id="anthropic/claude",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a", matched=True)],
    )
    with (
        patch(
            "ai_professor.pipeline.benchmark_repropose.run_step_a",
            return_value=reconstruction,
        ) as step_a,
        patch(
            "ai_professor.pipeline.benchmark_repropose.judge_reconstruction_with_judges",
            return_value=new_case,
        ),
    ):
        updated, generated_count = append_proposer_to_results(
            [done, pending],
            proposer_model_id="anthropic/claude",
            llm=MagicMock(),
            judge_model_ids=["judge/a"],
        )
    assert generated_count == 1
    assert step_a.call_count == 1
    assert any(
        case.proposer_model_id == "anthropic/claude" for case in updated[1].benchmark_cases
    )


def test_append_proposer_skips_failed_paper_and_continues() -> None:
    first = _sample_result()
    first.seed_paper_id = "paper-1"
    first.benchmark_cases = [
        ReconstructionBenchmarkCase(
            proposer="gpt",
            proposer_model_id="openai/gpt",
            reconstruction=ReconstructionResult(hypotheses=[_idea("A")], selected_proxy=_idea("A")),
            verdicts=[_verdict("judge/a")],
        )
    ]
    first.participants = {"gpt": "openai/gpt"}
    first.reference_context = _stored_context()
    second = _sample_result()
    second.seed_paper_id = "paper-2"
    second.seed_paper_title = "Paper 2"
    second.seed_query = "Paper 2"
    second.benchmark_cases = list(first.benchmark_cases)
    second.participants = {"gpt": "openai/gpt"}
    second.reference_context = _stored_context()
    second.reference_context.target_paper = PaperRecord(
        paper_id="paper-2",
        title="Paper 2",
        abstract="Paper 2 abstract",
        source="seed",
    )
    reconstruction = ReconstructionResult(hypotheses=[_idea("B")], selected_proxy=_idea("B"))
    new_case = ReconstructionBenchmarkCase(
        proposer="claude",
        proposer_model_id="anthropic/claude",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a", matched=True)],
    )
    events: list[tuple[str, dict]] = []

    def _step_a(context, **kwargs):
        title = context.target_paper.title if context.target_paper else ""
        if title == "Paper title":
            raise ValueError("boom")
        return reconstruction

    with (
        patch(
            "ai_professor.pipeline.benchmark_repropose.run_step_a",
            side_effect=_step_a,
        ),
        patch(
            "ai_professor.pipeline.benchmark_repropose.judge_reconstruction_with_judges",
            return_value=new_case,
        ),
    ):
        updated, generated_count = append_proposer_to_results(
            [first, second],
            proposer_model_id="anthropic/claude",
            llm=MagicMock(),
            judge_model_ids=["judge/a"],
            audit=lambda event, payload: events.append((event, payload)),
        )
    assert generated_count == 1
    assert any(event == "append_idea_paper_failed" for event, _ in events)
    assert any(
        case.proposer_model_id == "anthropic/claude" for case in updated[1].benchmark_cases
    )
    assert not any(
        case.proposer_model_id == "anthropic/claude" for case in updated[0].benchmark_cases
    )


def test_append_models_request_accepts_idea_only() -> None:
    from ai_professor.jobs.models import AppendJudgeRequest

    request = AppendJudgeRequest(
        idea_model_ids=[" anthropic/claude ", "anthropic/claude"],
        idea_judge_model_ids=[" judge/a ", "judge/a"],
    )
    assert request.idea_model_ids == ["anthropic/claude"]
    assert request.judge_model_ids == []
    assert request.judge_model_id is None
    assert request.idea_judge_model_ids == ["judge/a"]


def test_append_models_request_requires_at_least_one_model() -> None:
    from ai_professor.jobs.models import AppendJudgeRequest

    with pytest.raises(ValueError, match="At least one"):
        AppendJudgeRequest()


def test_append_models_request_requires_active_judge_for_idea_models() -> None:
    from ai_professor.jobs.models import AppendJudgeRequest

    with pytest.raises(ValueError, match="idea_judge_model_ids"):
        AppendJudgeRequest(
            idea_model_ids=["anthropic/claude"],
            idea_judge_model_ids=[],
        )


def test_append_proposer_can_evaluate_with_filtered_judges_and_keep_full_summary() -> None:
    result = _sample_result()
    result.benchmark_cases[0].verdicts.append(_verdict("judge/b", matched=False))
    result.benchmark_summary = aggregate_benchmark_summary(
        result.benchmark_cases,
        judge_model_ids=["judge/a", "judge/b"],
        total_papers=1,
    )
    reconstruction = ReconstructionResult(hypotheses=[_idea("B")], selected_proxy=_idea("B"))
    new_case = ReconstructionBenchmarkCase(
        proposer="claude",
        proposer_model_id="anthropic/claude",
        reconstruction=reconstruction,
        verdicts=[_verdict("judge/a", matched=True)],
    )

    with (
        patch(
            "ai_professor.pipeline.benchmark_repropose.run_step_a",
            return_value=reconstruction,
        ),
        patch(
            "ai_professor.pipeline.benchmark_repropose.judge_reconstruction_with_judges",
            return_value=new_case,
        ) as judge_fn,
    ):
        updated, generated_count = append_proposer_to_results(
            [result],
            proposer_model_id="anthropic/claude",
            llm=MagicMock(),
            judge_model_ids=["judge/a"],
            summary_judge_model_ids=["judge/a", "judge/b"],
        )

    assert generated_count == 1
    assert judge_fn.call_args.kwargs["judge_model_ids"] == ["judge/a"]
    summary = updated[0].benchmark_summary
    assert summary is not None
    assert summary.judge_model_ids == ["judge/a", "judge/b"]
    assert [item.judge_model_id for item in summary.per_judge] == ["judge/a", "judge/b"]
