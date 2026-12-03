"""Tests for CSV seed paper import."""

from pathlib import Path

import pytest

from ai_professor.config import Settings
from ai_professor.search.csv_seeds import (
    copy_csv_into_run_dir,
    parse_seed_papers_csv,
    resolve_csv_file,
    resolve_run_csv_file,
    resolve_run_csv_meta,
    save_uploaded_csv,
)


def test_parse_icml_oral_subset_csv() -> None:
    csv_path = Path(__file__).resolve().parents[1] / "ICML_2026_Oral_subset_10.csv"
    if not csv_path.is_file():
        pytest.skip(f"Sample CSV not present: {csv_path.name}")
    titles = parse_seed_papers_csv(csv_path.read_text(encoding="utf-8"))
    assert len(titles) == 10
    assert titles[0].startswith("dnaHNet:")


def test_parse_single_column_titles() -> None:
    content = "Title\nPaper A\nPaper B\n"
    assert parse_seed_papers_csv(content) == ["Paper A", "Paper B"]


def test_parse_dedupes_titles() -> None:
    content = "Title\nPaper A\npaper a\nPaper B\n"
    assert parse_seed_papers_csv(content) == ["Paper A", "Paper B"]


def test_parse_empty_csv_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_seed_papers_csv("")


def test_save_and_resolve_uploaded_csv(tmp_path: Path) -> None:
    settings = Settings(
        openrouter_api_key="test-key",
        data_output_dir=tmp_path / "data",
        log_output_dir=tmp_path / "logs",
    )
    content = b"Title\nQuantum Error Correction\nMany-body Quantum Chaos\n"
    saved = save_uploaded_csv(content, "ICML_2026_Oral_subset_10.csv", settings=settings)
    assert saved.csv_id
    assert saved.filename == "ICML_2026_Oral_subset_10.csv"
    assert saved.titles == ["Quantum Error Correction", "Many-body Quantum Chaos"]
    path, filename = resolve_csv_file(saved.csv_id, settings)
    assert path.is_file()
    assert filename == "ICML_2026_Oral_subset_10.csv"
    assert path.read_bytes() == content


def test_copy_csv_into_run_dir(tmp_path: Path) -> None:
    settings = Settings(
        openrouter_api_key="test-key",
        data_output_dir=tmp_path / "data",
        log_output_dir=tmp_path / "logs",
    )
    saved = save_uploaded_csv(b"Title\nPaper A\n", "seeds.csv", settings=settings)
    run_dir = tmp_path / "logs" / "run-1"
    copied = copy_csv_into_run_dir(saved.csv_id, run_dir, settings=settings)
    assert copied is not None
    path, filename = copied
    assert path.is_file()
    assert filename == "seeds.csv"
    resolved = resolve_run_csv_file(run_dir)
    assert resolved is not None
    assert resolved[1] == "seeds.csv"
    csv_id, display_name = resolve_run_csv_meta(run_dir)
    assert csv_id == saved.csv_id
    assert display_name == "seeds.csv"
