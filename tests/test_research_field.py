"""Tests for History research-field labels."""

from pathlib import Path

from ai_professor.jobs.research_field import (
    research_field_from_csv_filename,
    research_field_from_text,
    resolve_research_field,
)


def test_research_field_from_csv_filename():
    assert research_field_from_csv_filename("nature_physics.csv") == "Physics"
    assert research_field_from_csv_filename("nature_chemistry.csv") == "Chemistry"
    assert research_field_from_csv_filename("icml_2026_oral.csv") == "ML"
    assert research_field_from_csv_filename(None) is None


def test_research_field_from_artifact_prefix(tmp_path: Path):
    (tmp_path / "nature_medicine__reconstruction_benchmark_results.csv").write_text("x")
    assert resolve_research_field(run_dir=tmp_path) == "Medicine"


def test_research_field_from_title_fallback():
    assert research_field_from_text("How much do language models memorize?") == "ML"
    assert research_field_from_text("Demonstration of low-overhead quantum error correction codes") == "Physics"
