from unittest.mock import MagicMock, patch

import pytest

from ai_professor.llm.openrouter import (
    OpenRouterClient,
    OpenRouterError,
    _summarize_openrouter_response,
    parse_json_response,
)


def test_parse_json_response_rejects_none() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_json_response(None)


def test_parse_json_response_parses_object() -> None:
    data = parse_json_response('{"title": "test"}')
    assert data["title"] == "test"


def test_parse_json_response_salvages_tournament_ballot() -> None:
    raw = 'Here is my verdict:\n{"winner": "B", "rationale": "Candidate B is stronger."}'
    data = parse_json_response(raw)
    assert data["winner"] == "B"
    assert "stronger" in data["rationale"]


def test_parse_json_response_repairs_truncated_string() -> None:
    raw = (
        '{\n  "hypotheses": [\n    {\n      "title": "Learned priors",\n'
        '      "summary": "This idea explores how truncat'
    )
    data = parse_json_response(raw)
    assert data["hypotheses"][0]["title"] == "Learned priors"
    assert data["hypotheses"][0]["summary"].startswith("This idea explores")


def test_parse_json_response_repairs_unclosed_containers() -> None:
    raw = '{"hypotheses": [{"title": "A", "support_refs": ["ref-001", "ref-002"'
    data = parse_json_response(raw)
    assert data["hypotheses"][0]["support_refs"] == ["ref-001", "ref-002"]


def test_parse_json_response_repairs_dangling_key() -> None:
    raw = '{"selection_rationale": "best fit", "hypotheses"'
    data = parse_json_response(raw)
    assert data["selection_rationale"] == "best fit"
    assert "hypotheses" not in data


def test_parse_json_response_repairs_missing_comma_between_keys() -> None:
    raw = (
        '{\n  "hypotheses": [\n'
        '    {\n      "title": "A",\n      "summary": "first"\n    }\n'
        '    {\n      "title": "B",\n      "summary": "second"\n    }\n'
        "  ],\n"
        '  "selection_rationale": "both fit"\n}'
    )
    data = parse_json_response(raw)
    assert len(data["hypotheses"]) == 2
    assert data["hypotheses"][1]["title"] == "B"


def test_parse_json_response_repairs_missing_comma_after_object_value() -> None:
    raw = '{\n  "title": "A"\n  "summary": "missing comma above"\n}'
    data = parse_json_response(raw)
    assert data["title"] == "A"
    assert data["summary"] == "missing comma above"


def test_parse_json_response_walks_back_past_corrupt_tail() -> None:
    raw = (
        '{\n  "hypotheses": [\n'
        '    {"title": "good", "summary": "ok"}\n'
        "  ],\n"
        '  "selection_rationale": "ok",\n'
        '  "corrupt": {"nested": "still open"'
    )
    # Truncated corrupt tail should not prevent recovering the valid prefix.
    data = parse_json_response(raw)
    assert data["hypotheses"][0]["title"] == "good"
    assert data["selection_rationale"] == "ok"


def test_chat_json_retries_multiple_times_before_failure() -> None:
    settings = MagicMock()
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.proxy_url = None

    bad_json = MagicMock()
    bad_json.status_code = 200
    bad_json.json.return_value = {
        "model": "anthropic/claude-opus-4.8",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": "not json at all"},
            }
        ],
    }

    client = OpenRouterClient(settings)
    with patch.object(client._client, "post", return_value=bad_json) as post:
        with pytest.raises(ValueError):
            client.chat_json("anthropic/claude-opus-4.8", "system", "user", max_attempts=3)

    assert post.call_count == 3


def test_summarize_openrouter_response_omits_reasoning_blob() -> None:
    summary = _summarize_openrouter_response(
        {
            "model": "moonshotai/kimi-k2.6-20260420",
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": None,
                        "reasoning": "x" * 10_000,
                    },
                }
            ],
        }
    )
    assert "x" * 100 not in summary
    assert "finish_reason='length'" in summary
    assert "reasoning_present=True" in summary


def test_chat_json_uses_higher_max_tokens_without_disabling_reasoning() -> None:
    settings = MagicMock()
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.proxy_url = None

    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "model": "moonshotai/kimi-k2.6-20260420",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": '{"ok": true}'},
            }
        ],
    }

    client = OpenRouterClient(settings)
    with patch.object(client._client, "post", return_value=response) as post:
        data = client.chat_json("~moonshotai/kimi-latest", "system", "user")

    assert data == {"ok": True}
    payload = post.call_args.kwargs["json"]
    assert payload["max_tokens"] == 16384
    assert "reasoning" not in payload


def test_chat_retries_when_reasoning_exhausts_output_budget() -> None:
    settings = MagicMock()
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.proxy_url = None

    empty_length = MagicMock()
    empty_length.status_code = 200
    empty_length.json.return_value = {
        "model": "moonshotai/kimi-k2.6-20260420",
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": None, "reasoning": "thinking..."},
            }
        ],
    }

    success = MagicMock()
    success.status_code = 200
    success.json.return_value = {
        "model": "moonshotai/kimi-k2.6-20260420",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": '{"novelty": {"verdict": "failed"}}'},
            }
        ],
    }

    client = OpenRouterClient(settings)
    with patch.object(
        client._client, "post", side_effect=[empty_length, success]
    ) as post:
        data = client.chat_json("~moonshotai/kimi-latest", "system", "user")

    assert data["novelty"]["verdict"] == "failed"
    assert post.call_count == 2
    retry_payload = post.call_args_list[1].kwargs["json"]
    assert retry_payload["max_tokens"] == 32768
    assert "reasoning" not in retry_payload


def test_chat_raises_compact_error_when_retry_also_empty() -> None:
    settings = MagicMock()
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.proxy_url = None

    empty_length = MagicMock()
    empty_length.status_code = 200
    empty_length.json.return_value = {
        "model": "moonshotai/kimi-k2.6-20260420",
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": None, "reasoning": "thinking..."},
            }
        ],
    }

    client = OpenRouterClient(settings)
    with patch.object(client._client, "post", return_value=empty_length):
        with pytest.raises(OpenRouterError, match="empty content") as exc:
            client.chat_json("~moonshotai/kimi-latest", "system", "user")

    assert "thinking..." not in str(exc.value)


def test_chat_falls_back_to_non_stream_when_streaming_empty() -> None:
    settings = MagicMock()
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.proxy_url = None

    class _FakeStreamResponse:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"reasoning":"thinking..."},"finish_reason":"length"}]}'
            yield "data: [DONE]"

    class _FakeHttpClient:
        def stream(self, *_args, **_kwargs):
            return _FakeStreamResponse()

        def post(self, *_args, **_kwargs):
            response = MagicMock()
            response.status_code = 200
            response.json.return_value = {
                "model": "google/gemini-2.5-pro",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"ok": true}'},
                    }
                ],
            }
            return response

    client = OpenRouterClient(settings, stream_emit=lambda *_args, **_kwargs: None)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(client, "_client", _FakeHttpClient())
    try:
        data = client.chat_json(
            "google/gemini-2.5-pro",
            "system",
            "user",
            stream_meta={"phase": "test"},
        )
    finally:
        monkeypatch.undo()

    assert data == {"ok": True}


def test_chat_retries_on_openrouter_rate_limit() -> None:
    settings = MagicMock()
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.proxy_url = None

    rate_limited = MagicMock()
    rate_limited.status_code = 429
    rate_limited.text = '{"error":{"message":"temporarily rate-limited upstream"}}'

    success = MagicMock()
    success.status_code = 200
    success.json.return_value = {
        "model": "anthropic/claude-opus-4.8",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": '{"ok": true}'},
            }
        ],
    }

    client = OpenRouterClient(settings)
    with patch.object(
        client._client, "post", side_effect=[rate_limited, success]
    ) as post:
        with patch("ai_professor.llm.openrouter.time.sleep") as sleep:
            data = client.chat_json("anthropic/claude-opus-4.8", "system", "user")

    assert data == {"ok": True}
    assert post.call_count == 2
    sleep.assert_called_once()


def test_chat_retries_on_http_200_body_level_500() -> None:
    """OpenRouter may return HTTP 200 with error.code=500 and no choices."""
    settings = MagicMock()
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.proxy_url = None

    body_500 = MagicMock()
    body_500.status_code = 200
    body_500.json.return_value = {
        "error": {"message": "Internal Server Error", "code": 500}
    }

    success = MagicMock()
    success.status_code = 200
    success.json.return_value = {
        "model": "openai/gpt-5.6-sol-pro",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": '{"matched": true, "rationale": "ok"}'},
            }
        ],
    }

    client = OpenRouterClient(settings)
    with patch.object(
        client._client, "post", side_effect=[body_500, body_500, success]
    ) as post:
        with patch("ai_professor.llm.openrouter.time.sleep") as sleep:
            data = client.chat_json("openai/gpt-5.6-sol-pro", "system", "user")

    assert data["matched"] is True
    assert post.call_count == 3
    assert sleep.call_count == 2


def test_chat_raises_after_exhausted_body_level_500_retries() -> None:
    settings = MagicMock()
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.proxy_url = None

    body_500 = MagicMock()
    body_500.status_code = 200
    body_500.json.return_value = {
        "error": {"message": "Internal Server Error", "code": 500}
    }

    client = OpenRouterClient(settings)
    with patch.object(client._client, "post", return_value=body_500) as post:
        with patch("ai_professor.llm.openrouter.time.sleep"):
            with pytest.raises(OpenRouterError, match="Internal Server Error") as exc:
                client.chat("openai/gpt-5.6-sol-pro", "system", "user")

    assert exc.value.status_code == 500
    assert post.call_count == 5
