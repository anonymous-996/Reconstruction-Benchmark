"""Tests for reconstruction mode API validation."""

from ai_professor.jobs.models import InputMode, StartRunRequest

MODELS = [
    "deepseek/deepseek-v4-pro",
    "google/gemini-3.1-pro-preview",
    "openai/gpt-5.5",
    "anthropic/claude-opus-4.8",
]


def test_reconstruction_request_accepts_batch_seed_papers() -> None:
    request = StartRunRequest.model_validate(
        {
            "input_mode": "reconstruction",
            "seed_papers": ["local:abc123", "local:def456"],
            "models": MODELS,
        }
    )
    assert request.input_mode == InputMode.RECONSTRUCTION
    assert request.seed_papers == ["local:abc123", "local:def456"]


def test_reconstruction_request_requires_at_least_one_seed_paper() -> None:
    try:
        StartRunRequest.model_validate(
            {
                "input_mode": "reconstruction",
                "models": MODELS,
            }
        )
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_reconstruction_accepts_judge_model_ids() -> None:
    request = StartRunRequest.model_validate(
        {
            "input_mode": "reconstruction",
            "seed_papers": ["local:abc123"],
            "models": MODELS,
            "judge_model_ids": ["anthropic/claude-opus-4.8"],
        }
    )
    assert request.judge_model_ids == ["anthropic/claude-opus-4.8"]
    request = StartRunRequest.model_validate(
        {
            "input_mode": "reference_pipeline",
            "seed_papers": ["local:abc123"],
            "models": MODELS,
        }
    )
    assert request.input_mode == InputMode.RECONSTRUCTION


def test_reconstruction_accepts_single_model() -> None:
    request = StartRunRequest.model_validate(
        {
            "input_mode": "reconstruction",
            "seed_papers": ["local:abc123"],
            "models": ["deepseek/deepseek-v4-pro"],
        }
    )
    assert request.input_mode == InputMode.RECONSTRUCTION
    assert request.models == ["deepseek/deepseek-v4-pro"]


def test_reconstruction_accepts_legacy_reference_pipeline_alias() -> None:
    request = StartRunRequest.model_validate(
        {
            "input_mode": "reference_pipeline",
            "seed_papers": ["local:abc123"],
            "models": ["openai/gpt-5.5"],
        }
    )
    assert request.input_mode == InputMode.RECONSTRUCTION


def test_reconstruction_rejects_hindsight_settings() -> None:
    try:
        StartRunRequest.model_validate(
            {
                "input_mode": "reconstruction",
                "seed_papers": ["local:abc123"],
                "models": MODELS,
                "evaluation_mode": "hindsight",
                "cutoff_date": "2024-01-01",
            }
        )
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_generation_mode_still_requires_seed_paper() -> None:
    try:
        StartRunRequest.model_validate(
            {
                "input_mode": "generation",
                "models": MODELS,
            }
        )
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_generation_accepts_legacy_seed_paper_alias() -> None:
    request = StartRunRequest.model_validate(
        {
            "input_mode": "seed_paper",
            "seed_papers": ["local:abc123"],
            "models": MODELS,
        }
    )
    assert request.input_mode == InputMode.GENERATION
