"""Historical job loading must not block startup on seed-title network lookups."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from ai_professor.jobs.manager import RunJobManager, _seed_paper_titles_for
from ai_professor.models.enums import InputMode
from ai_professor.models.schemas import PipelineResult


def test_seed_paper_titles_for_skips_network_when_resolve_missing_false() -> None:
    papers = ["arxiv:2401.00001", "a missing seed title query"]
    with patch("ai_professor.jobs.manager._resolve_display_titles") as resolve:
        titles = _seed_paper_titles_for(
            papers,
            existing=["Only one title"],
            resolve_missing=False,
        )
    resolve.assert_not_called()
    assert titles == papers


def test_seed_paper_titles_for_falls_back_to_refs_offline() -> None:
    papers = ["arxiv:2401.00001", "some title query"]
    with patch("ai_professor.jobs.manager._resolve_display_titles") as resolve:
        titles = _seed_paper_titles_for(papers, resolve_missing=False)
    resolve.assert_not_called()
    assert titles == papers


def test_load_historical_runs_does_not_resolve_titles_over_network(tmp_path: Path) -> None:
    run_dir = tmp_path / "20260101T000000Z-abc123"
    run_dir.mkdir()
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    seeds = [
        "Electrochemical defluorinative Matteson-type homologation",
        "another unresolved seed",
    ]
    result = PipelineResult(
        run_id=run_dir.name,
        started_at=started,
        completed_at=started,
        seed_paper_id="local:1",
        seed_paper_title="2 seed papers",
        seed_query=seeds[0],
        input_mode=InputMode.GENERATION,
        participants={"a": "model-a", "b": "model-b"},
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
    )
    (run_dir / "job_summary.json").write_text(
        json.dumps(
            {
                "seed_papers": seeds,
                "results": [json.loads(result.model_dump_json())],
            }
        ),
        encoding="utf-8",
    )

    manager = RunJobManager()
    with patch("ai_professor.jobs.manager._resolve_display_titles") as resolve:
        manager.load_historical_runs(tmp_path)

    resolve.assert_not_called()
    job = manager.get_job(run_dir.name)
    assert job is not None
    assert job.seed_paper_titles == seeds
