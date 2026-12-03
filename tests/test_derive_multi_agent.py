"""Tests for deriving Multi-agent reconstruction runs from frozen Default refs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ai_professor.models.enums import InputMode, ReconstructionMode
from ai_professor.models.schemas import (
    PaperRecord,
    PipelineResult,
    ReferenceContext,
    ReferenceEntry,
)
from ai_professor.pipeline.derive_multi_agent import (
    FrozenRefsBundle,
    FrozenSeedPaper,
    collect_frozen_seeds_from_default_run,
    fingerprint_reference_context,
    load_frozen_refs_bundle,
    save_frozen_refs_bundle,
)


def _context(*, abstract_suffix: str = "") -> ReferenceContext:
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
                    abstract=f"Abstract A{abstract_suffix}",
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


def _result(*, context: ReferenceContext | None = None) -> PipelineResult:
    now = datetime.now(timezone.utc)
    return PipelineResult(
        run_id="source-run",
        seed_query="arxiv:1234.5678",
        seed_paper_id="paper-1",
        seed_paper_title="Paper title",
        seed_paper_abstract="Paper abstract",
        input_mode=InputMode.RECONSTRUCTION,
        reconstruction_mode=ReconstructionMode.DEFAULT,
        reference_context=context if context is not None else _context(),
        started_at=now,
        completed_at=now,
        participants={"a": "openai/a", "b": "openai/b", "c": "openai/c"},
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
    )


def test_fingerprint_is_stable_for_identical_visible_refs() -> None:
    left = fingerprint_reference_context(_context())
    right = fingerprint_reference_context(_context())
    assert left == right
    assert len(left) == 64


def test_fingerprint_changes_when_visible_content_changes() -> None:
    left = fingerprint_reference_context(_context())
    right = fingerprint_reference_context(_context(abstract_suffix=" changed"))
    assert left != right


def test_collect_and_roundtrip_frozen_bundle(tmp_path: Path) -> None:
    bundle = collect_frozen_seeds_from_default_run(
        [_result()],
        source_run_id="source-run",
    )
    assert bundle.source_run_id == "source-run"
    assert len(bundle.papers) == 1
    assert bundle.papers[0].refs_fingerprint
    assert bundle.seed_refs_in_order() == ["arxiv:1234.5678"]

    path = save_frozen_refs_bundle(tmp_path, bundle)
    assert path.is_file()
    loaded = load_frozen_refs_bundle(tmp_path)
    assert loaded is not None
    assert loaded.source_run_id == "source-run"
    assert loaded.papers[0].refs_fingerprint == bundle.papers[0].refs_fingerprint
    assert loaded.by_seed_ref()["arxiv:1234.5678"].references[0].anonymous_id == "ref-001"


def test_collect_rejects_multi_agent_source() -> None:
    result = _result()
    result.reconstruction_mode = ReconstructionMode.MULTI_AGENT
    with pytest.raises(ValueError, match="Default reconstruction"):
        collect_frozen_seeds_from_default_run([result], source_run_id="source-run")


def test_collect_requires_usable_refs() -> None:
    result = _result()
    result.reference_context = None
    with pytest.raises(ValueError, match="usable frozen refs|missing frozen"):
        collect_frozen_seeds_from_default_run([result], source_run_id="source-run")


def test_reconstruction_uses_frozen_refs_without_re_resolve(tmp_path: Path) -> None:
    from ai_professor.config import Settings
    from ai_professor.models.schemas import ReconstructionBenchmarkCase, ReconstructionResult
    from ai_professor.pipeline.orchestrator import PipelineOrchestrator

    context = _context()
    bundle = FrozenRefsBundle(
        source_run_id="source-run",
        papers=[
            FrozenSeedPaper(
                seed_ref="arxiv:1234.5678",
                seed_paper_id="paper-1",
                seed_paper_title="Paper title",
                seed_paper_abstract="Paper abstract",
                reference_context=context,
                refs_fingerprint=fingerprint_reference_context(context),
            )
        ],
    )
    save_frozen_refs_bundle(tmp_path, bundle)

    settings = MagicMock(spec=Settings)
    settings.reconstruction_judge_model = "openai/judge"
    settings.reconstruction_judge_concurrency = 1
    settings.registry_for_models.return_value = {
        "a": "openai/a",
        "b": "openai/b",
        "c": "openai/c",
    }
    orch = PipelineOrchestrator(settings)
    llm = MagicMock()
    search = MagicMock()
    events: list[tuple[str, dict]] = []

    def emit(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    fake_case = ReconstructionBenchmarkCase(
        proposer="system",
        proposer_model_id="multi-agent",
        reconstruction=ReconstructionResult(hypotheses=[]),
        verdicts=[],
    )
    from ai_professor.models.schemas import ReconstructionBenchmarkSummary

    fake_summary = ReconstructionBenchmarkSummary(
        total_papers=1,
        judge_model_ids=["openai/judge"],
        per_model=[],
    )

    with (
        patch(
            "ai_professor.pipeline.orchestrator.build_reference_context",
            side_effect=AssertionError("must not re-resolve frozen refs"),
        ) as build_refs,
        patch(
            "ai_professor.pipeline.orchestrator.extract_ground_truth",
            return_value=None,
        ),
        patch(
            "ai_professor.pipeline.orchestrator.run_multi_agent_reconstruction_case",
            return_value=(fake_case, [], []),
        ),
        patch(
            "ai_professor.pipeline.orchestrator.aggregate_benchmark_summary",
            return_value=fake_summary,
        ),
        patch(
            "ai_professor.pipeline.orchestrator.save_benchmark_checkpoint",
        ),
        patch(
            "ai_professor.pipeline.orchestrator.delete_checkpoint",
        ),
    ):
        results = orch._run_reconstruction(
            run_id="derived-run",
            run_dir=tmp_path,
            started_at=datetime.now(timezone.utc),
            llm=llm,
            search=search,
            model_registry={"a": "openai/a", "b": "openai/b", "c": "openai/c"},
            emit=emit,
            check_cancelled=lambda: None,
            should_cancel=None,
            seed_paper_refs=["arxiv:1234.5678"],
            judge_model_ids=["openai/judge"],
            resume=None,
            reconstruction_mode=ReconstructionMode.MULTI_AGENT,
            frozen_refs=bundle,
            source_run_id="source-run",
        )

    build_refs.assert_not_called()
    resolved_events = [payload for event, payload in events if event == "references_resolved"]
    assert resolved_events
    assert resolved_events[0]["frozen_refs"] is True
    assert resolved_events[0]["source_run_id"] == "source-run"
    assert results
    assert results[0].reference_context is not None
    assert results[0].reconstruction_mode == ReconstructionMode.MULTI_AGENT
