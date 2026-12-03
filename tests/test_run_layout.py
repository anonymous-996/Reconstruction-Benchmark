"""Unit tests for categorized run directory layout."""

from __future__ import annotations

from pathlib import Path

from ai_professor.jobs.run_layout import (
    allocate_run_dir,
    category_for_run,
    iter_run_dirs,
    iter_run_marker_files,
    resolve_run_dir,
    run_dir,
)
from ai_professor.models.enums import EvaluationMode, InputMode, ReconstructionMode


def test_category_for_run_matrix() -> None:
    assert (
        category_for_run(input_mode=InputMode.GENERATION, evaluation_mode=EvaluationMode.DEFAULT)
        == "generation/default"
    )
    assert (
        category_for_run(input_mode=InputMode.GENERATION, evaluation_mode=EvaluationMode.HINDSIGHT)
        == "generation/hindsight"
    )
    assert (
        category_for_run(input_mode=InputMode.GENERATION, evaluation_mode=EvaluationMode.X)
        == "generation/x"
    )
    assert (
        category_for_run(
            input_mode=InputMode.RECONSTRUCTION,
            reconstruction_mode=ReconstructionMode.DEFAULT,
        )
        == "reconstruction/default"
    )
    assert (
        category_for_run(
            input_mode=InputMode.RECONSTRUCTION,
            reconstruction_mode=ReconstructionMode.MULTI_AGENT,
        )
        == "reconstruction/multi_agent"
    )


def test_resolve_categorized_and_legacy(tmp_path: Path) -> None:
    rid = "20260101T000000Z-abc123"
    legacy = tmp_path / rid
    legacy.mkdir()
    assert resolve_run_dir(tmp_path, rid) == legacy

    rid2 = "20260102T000000Z-def456"
    allocated = allocate_run_dir(tmp_path, rid2, category="reconstruction/multi_agent")
    assert allocated == tmp_path / "reconstruction/multi_agent" / rid2
    assert resolve_run_dir(tmp_path, rid2) == allocated
    assert run_dir(tmp_path, rid2) == allocated


def test_iter_run_dirs_and_markers(tmp_path: Path) -> None:
    a = allocate_run_dir(tmp_path, "20260101T000000Z-aaa111", category="generation/default")
    b = allocate_run_dir(tmp_path, "20260102T000000Z-bbb222", category="reconstruction/default")
    (a / "summary.json").write_text("{}", encoding="utf-8")
    (b / "job_summary.json").write_text("{}", encoding="utf-8")
    flat = tmp_path / "20260103T000000Z-ccc333"
    flat.mkdir()
    (flat / "failed.json").write_text("{}", encoding="utf-8")

    dirs = {p.name for p in iter_run_dirs(tmp_path)}
    assert dirs == {
        "20260101T000000Z-aaa111",
        "20260102T000000Z-bbb222",
        "20260103T000000Z-ccc333",
    }
    markers = {p.parent.name for p in iter_run_marker_files(tmp_path, "job_summary.json")}
    assert markers == {"20260102T000000Z-bbb222"}
