"""Tests for cooperative run cancellation."""

from __future__ import annotations

import pytest

from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.pipeline.idea_cycle import IdeaCycleRunner
from ai_professor.models.schemas import PaperRecord


class _SettingsStub:
    openrouter_api_key = "test-key"
    openrouter_base_url = "https://openrouter.ai/api/v1"
    proxy_url = None
    max_debate_rounds = 1


def test_openrouter_streaming_raises_when_cancel_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    client = OpenRouterClient(_SettingsStub(), should_cancel=lambda: True)  # type: ignore[arg-type]

    class _FakeResponse:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def iter_lines(self):
            yield "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}"

    class _FakeHttpClient:
        def stream(self, *_args, **_kwargs):
            return _FakeResponse()

    monkeypatch.setattr(client, "_client", _FakeHttpClient())
    monkeypatch.setattr(client, "_emit_stream", lambda *_args, **_kwargs: None)

    with pytest.raises(RunCancelledError):
        client._chat_streaming(
            "https://example.com/chat/completions",
            {"model": "test"},
            stream_id="abc",
            stream_meta={"model_id": "test"},
        )


def test_idea_cycle_checks_cancel_before_generate(monkeypatch: pytest.MonkeyPatch) -> None:
    cancelled = {"value": False}

    def should_cancel() -> bool:
        return cancelled["value"]

    runner = IdeaCycleRunner(
        _SettingsStub(),  # type: ignore[arg-type]
        llm=object(),  # type: ignore[arg-type]
        search=object(),  # type: ignore[arg-type]
        should_cancel=should_cancel,
    )
    seed = PaperRecord(
        paper_id="arxiv:1234.5678",
        title="Seed",
        abstract="Abstract",
        source="arxiv",
    )
    cancelled["value"] = True

    with pytest.raises(RunCancelledError):
        runner.run_session(
            proposer_slot="gpt",
            reviewer_slots=["claude", "gemini", "deepseek"],
            model_registry={
                "gpt": "openai/gpt-5.5",
                "claude": "anthropic/claude-opus-4.8",
                "gemini": "google/gemini-3.1-pro-preview",
                "deepseek": "deepseek/deepseek-v4-pro",
            },
            seed_paper=seed,
        )
