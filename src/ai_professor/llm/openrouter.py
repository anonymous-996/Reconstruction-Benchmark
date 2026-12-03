"""OpenRouter client (OpenAI-compatible chat completions)."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import httpx

from ai_professor.config import Settings
from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.llm.cost_tracker import CostTracker

logger = logging.getLogger(__name__)

_JSON_SUFFIXES = (
    "\n\nRespond with valid JSON only.",
    "\n\nRespond with valid JSON only. No prose, no markdown, no reasoning text.",
    (
        '\n\nRespond with valid JSON only. Use exactly this shape: '
        '{"winner": "A" or "B", "rationale": "one short paragraph"}'
    ),
)

StreamEmit = Callable[[str, dict[str, Any]], None]

_OPENROUTER_MAX_RETRIES = 5
# Include 500: OpenRouter/upstream often returns transient server errors.
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
# OpenRouter may return HTTP 200 with {"error": {"code": 500, ...}} in the body
# when the upstream provider fails after headers are sent.
_RETRYABLE_BODY_ERROR_CODES = frozenset({429, 500, 502, 503, 504})


class OpenRouterError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _backoff_seconds(attempt: int) -> float:
    return min(5.0 * (2**attempt), 60.0)


def _body_error_code(data: dict[str, Any]) -> int | None:
    """Extract OpenRouter error.code from a JSON response body, if present."""
    error = data.get("error")
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    if isinstance(code, int):
        return code
    if isinstance(code, str) and code.isdigit():
        return int(code)
    return None


REASONING_DELTA_KEYS = ("reasoning", "reasoning_content")


def _split_delta(delta: dict[str, Any]) -> tuple[str, str]:
    content = str(delta.get("content") or "")
    reasoning = "".join(str(delta.get(key) or "") for key in REASONING_DELTA_KEYS)
    if not content and not reasoning:
        fallback = delta.get("text")
        if fallback:
            content = str(fallback)
    return content, reasoning


def _extract_message_content(data: dict[str, Any]) -> tuple[str | None, str | None]:
    body_code = _body_error_code(data)
    if body_code is not None and "choices" not in data:
        raise OpenRouterError(
            f"OpenRouter error in response body: {data}",
            status_code=body_code,
        )
    choice = data["choices"][0]
    message = choice["message"]
    content = message.get("content")
    finish_reason = choice.get("finish_reason")
    return content, finish_reason


def _summarize_openrouter_response(data: dict[str, Any]) -> str:
    try:
        choice = data["choices"][0]
        message = choice.get("message") or {}
        return (
            f"model={data.get('model')!r}, finish_reason={choice.get('finish_reason')!r}, "
            f"content_present={bool(message.get('content'))}, "
            f"reasoning_present={bool(message.get('reasoning'))}"
        )
    except (KeyError, IndexError, TypeError):
        return repr(data)[:500]


class OpenRouterClient:
    def __init__(
        self,
        settings: Settings,
        *,
        stream_emit: StreamEmit | None = None,
        should_cancel: Callable[[], bool] | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self._settings = settings
        self._stream_emit = stream_emit
        self._cost_tracker = cost_tracker
        self._should_cancel = should_cancel
        proxy = settings.proxy_url
        self._client = httpx.Client(
            timeout=httpx.Timeout(120.0, connect=30.0),
            proxy=proxy,
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "HTTP-Referer": "https://example.com/anonymous",
                "X-Title": "AI Professor",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenRouterClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _emit_stream(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._stream_emit is not None:
            self._stream_emit(event_type, payload)

    def _check_cancelled(self) -> None:
        if self._should_cancel and self._should_cancel():
            raise RunCancelledError("Run cancelled by user")

    def _should_retry_status(self, status_code: int, attempt: int, max_attempts: int) -> bool:
        return status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < max_attempts

    def _sleep_before_retry(
        self,
        *,
        status_code: int,
        model_id: str,
        attempt: int,
        max_attempts: int,
    ) -> None:
        wait = _backoff_seconds(attempt)
        logger.warning(
            "OpenRouter request failed (%s) for %s. Retrying in %.1fs (attempt %d/%d).",
            status_code,
            model_id,
            wait,
            attempt + 1,
            max_attempts,
        )
        time.sleep(wait)


    def _record_usage_payload(self, model_id: str, usage: dict[str, Any] | None) -> None:
        if self._cost_tracker is None or not usage:
            return
        prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion_tokens = int(
            usage.get("completion_tokens") or usage.get("output_tokens") or 0
        )
        raw_cost = usage.get("cost")
        if raw_cost is None and isinstance(usage.get("total_cost"), (int, float, str)):
            raw_cost = usage.get("total_cost")
        try:
            cost_usd = float(raw_cost) if raw_cost is not None else None
        except (TypeError, ValueError):
            cost_usd = None
        payload = self._cost_tracker.record_usage(
            model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        )
        self._emit_stream("llm_usage", payload)

    def _extract_usage(self, data: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(data, dict):
            return None
        usage = data.get("usage")
        return usage if isinstance(usage, dict) else None

    def _chat_streaming(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        stream_id: str,
        stream_meta: dict[str, Any],
    ) -> tuple[str, str | None]:
        payload = {
            **payload,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        content_parts: list[str] = []
        token_buffer: list[str] = []
        last_flush = time.monotonic()
        finish_reason: str | None = None

        def flush_tokens(*, force: bool = False) -> None:
            nonlocal last_flush
            if not token_buffer:
                return
            chunk = "".join(token_buffer)
            now = time.monotonic()
            if not force and len(chunk) < 20 and now - last_flush < 0.07:
                return
            token_buffer.clear()
            last_flush = now
            self._emit_stream(
                "llm_token",
                {"stream_id": stream_id, "token": chunk, "channel": "content"},
            )

        def emit_reasoning(text: str) -> None:
            if not text:
                return
            self._emit_stream(
                "llm_token",
                {"stream_id": stream_id, "token": text, "channel": "reasoning"},
            )

        self._emit_stream(
            "llm_stream_start",
            {
                "stream_id": stream_id,
                **stream_meta,
            },
        )

        model_id = str(stream_meta.get("model_id") or payload.get("model") or "unknown")
        try:
            for attempt in range(_OPENROUTER_MAX_RETRIES):
                self._check_cancelled()
                content_parts.clear()
                token_buffer.clear()
                try:
                    with self._client.stream("POST", url, json=payload) as response:
                        if response.status_code >= 400:
                            body = response.read().decode("utf-8", errors="replace")
                            if self._should_retry_status(
                                response.status_code,
                                attempt,
                                _OPENROUTER_MAX_RETRIES,
                            ):
                                self._sleep_before_retry(
                                    status_code=response.status_code,
                                    model_id=model_id,
                                    attempt=attempt,
                                    max_attempts=_OPENROUTER_MAX_RETRIES,
                                )
                                continue
                            raise OpenRouterError(
                                f"OpenRouter request failed ({response.status_code}): {body}",
                                status_code=response.status_code,
                            )
                        usage_data: dict[str, Any] | None = None
                        for line in response.iter_lines():
                            self._check_cancelled()
                            if not line or not line.startswith("data: "):
                                continue
                            data = line[6:].strip()
                            if data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                            except json.JSONDecodeError:
                                continue
                            chunk_usage = self._extract_usage(chunk)
                            if chunk_usage:
                                usage_data = chunk_usage
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            choice = choices[0]
                            if choice.get("finish_reason"):
                                finish_reason = str(choice["finish_reason"])
                            delta = choice.get("delta") or {}
                            content_text, reasoning_text = _split_delta(delta)
                            if reasoning_text:
                                emit_reasoning(reasoning_text)
                            if content_text:
                                content_parts.append(content_text)
                                token_buffer.append(content_text)
                                flush_tokens()
                        flush_tokens(force=True)
                        self._record_usage_payload(model_id, usage_data)
                    break
                except httpx.HTTPError as exc:
                    if attempt + 1 < _OPENROUTER_MAX_RETRIES:
                        self._sleep_before_retry(
                            status_code=503,
                            model_id=model_id,
                            attempt=attempt,
                            max_attempts=_OPENROUTER_MAX_RETRIES,
                        )
                        continue
                    raise OpenRouterError(
                        f"OpenRouter streaming request failed: {exc}"
                    ) from exc
        finally:
            self._emit_stream("llm_stream_end", {"stream_id": stream_id})

        body = "".join(content_parts).strip()
        if body:
            return body, finish_reason
        return "", finish_reason

    def chat(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.4,
        max_tokens: int = 4096,
        reasoning: dict[str, Any] | None = None,
        stream_meta: dict[str, Any] | None = None,
        _retry_on_length: bool = True,
    ) -> str:
        url = f"{self._settings.openrouter_base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning is not None:
            payload["reasoning"] = reasoning

        use_stream = self._stream_emit is not None and stream_meta is not None
        if use_stream:
            self._check_cancelled()
            stream_id = uuid4().hex[:12]
            meta = {"model_id": model_id, **stream_meta}
            content, finish_reason = self._chat_streaming(
                url,
                payload,
                stream_id=stream_id,
                stream_meta=meta,
            )
            if content.strip():
                return content
            if _retry_on_length:
                logger.warning(
                    "Streaming returned empty content for %s (finish_reason=%r); "
                    "retrying without stream with higher max_tokens",
                    model_id,
                    finish_reason,
                )
                return self.chat(
                    model_id,
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    max_tokens=max(max_tokens * 2, 8192),
                    reasoning=reasoning,
                    stream_meta=None,
                    _retry_on_length=True,
                )
            raise OpenRouterError(
                f"OpenRouter streaming returned empty content for model {model_id}"
            )

        self._check_cancelled()
        data: dict[str, Any] | None = None
        finish_reason: str | None = None
        content: str | None = None
        for attempt in range(_OPENROUTER_MAX_RETRIES):
            self._check_cancelled()
            try:
                response = self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                if attempt + 1 < _OPENROUTER_MAX_RETRIES:
                    self._sleep_before_retry(
                        status_code=503,
                        model_id=model_id,
                        attempt=attempt,
                        max_attempts=_OPENROUTER_MAX_RETRIES,
                    )
                    continue
                raise OpenRouterError(f"OpenRouter request failed: {exc}") from exc
            if response.status_code >= 400:
                if self._should_retry_status(
                    response.status_code,
                    attempt,
                    _OPENROUTER_MAX_RETRIES,
                ):
                    self._sleep_before_retry(
                        status_code=response.status_code,
                        model_id=model_id,
                        attempt=attempt,
                        max_attempts=_OPENROUTER_MAX_RETRIES,
                    )
                    continue
                raise OpenRouterError(
                    f"OpenRouter request failed ({response.status_code}): {response.text}",
                    status_code=response.status_code,
                )
            payload_data = response.json()
            if not isinstance(payload_data, dict):
                raise OpenRouterError(
                    f"Unexpected OpenRouter response type: {type(payload_data).__name__}"
                )
            body_code = _body_error_code(payload_data)
            if (
                body_code is not None
                and body_code in _RETRYABLE_BODY_ERROR_CODES
                and "choices" not in payload_data
                and attempt + 1 < _OPENROUTER_MAX_RETRIES
            ):
                self._sleep_before_retry(
                    status_code=body_code,
                    model_id=model_id,
                    attempt=attempt,
                    max_attempts=_OPENROUTER_MAX_RETRIES,
                )
                continue
            try:
                content, finish_reason = _extract_message_content(payload_data)
            except OpenRouterError:
                raise
            except (KeyError, IndexError, TypeError) as exc:
                raise OpenRouterError(
                    f"Unexpected OpenRouter response: {payload_data}",
                    status_code=_body_error_code(payload_data),
                ) from exc
            if content is not None and str(content).strip():
                data = payload_data
                break
            # Empty body: content_filter is often transient — retry same request.
            fr = (finish_reason or "").lower()
            if fr in {"content_filter", "content_filtered"} and attempt + 1 < _OPENROUTER_MAX_RETRIES:
                logger.warning(
                    "OpenRouter empty content (finish_reason=%r) for %s; retrying",
                    finish_reason,
                    model_id,
                )
                self._sleep_before_retry(
                    status_code=429,
                    model_id=model_id,
                    attempt=attempt,
                    max_attempts=_OPENROUTER_MAX_RETRIES,
                )
                data = payload_data
                continue
            data = payload_data
            break
        if data is None:
            raise OpenRouterError(f"OpenRouter request failed for model {model_id}")
        if content is None or not str(content).strip():
            if _retry_on_length and (finish_reason or "").lower() not in {
                "content_filter",
                "content_filtered",
            }:
                logger.warning(
                    "OpenRouter returned empty content (finish_reason=%r) for %s; "
                    "retrying with higher max_tokens",
                    finish_reason,
                    model_id,
                )
                return self.chat(
                    model_id,
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    max_tokens=max(max_tokens * 2, 8192),
                    reasoning=reasoning,
                    stream_meta=stream_meta,
                    _retry_on_length=False,
                )
            raise OpenRouterError(
                "OpenRouter returned empty content for model "
                f"{model_id}: {_summarize_openrouter_response(data)}"
            )
        self._record_usage_payload(model_id, self._extract_usage(data))
        return str(content)

    def list_models(self) -> list[dict[str, Any]]:
        url = f"{self._settings.openrouter_base_url.rstrip('/')}/models"
        data: dict[str, Any] | list[Any] | None = None
        for attempt in range(_OPENROUTER_MAX_RETRIES):
            try:
                response = self._client.get(url)
            except httpx.HTTPError as exc:
                if attempt + 1 < _OPENROUTER_MAX_RETRIES:
                    self._sleep_before_retry(
                        status_code=503,
                        model_id="models",
                        attempt=attempt,
                        max_attempts=_OPENROUTER_MAX_RETRIES,
                    )
                    continue
                raise OpenRouterError(f"OpenRouter models request failed: {exc}") from exc
            if response.status_code >= 400:
                if self._should_retry_status(
                    response.status_code,
                    attempt,
                    _OPENROUTER_MAX_RETRIES,
                ):
                    self._sleep_before_retry(
                        status_code=response.status_code,
                        model_id="models",
                        attempt=attempt,
                        max_attempts=_OPENROUTER_MAX_RETRIES,
                    )
                    continue
                raise OpenRouterError(
                    f"OpenRouter models request failed ({response.status_code}): {response.text}",
                    status_code=response.status_code,
                )
            data = response.json()
            break
        if data is None:
            raise OpenRouterError("OpenRouter models request failed")
        models = data.get("data", [])
        if not isinstance(models, list):
            raise OpenRouterError(f"Unexpected OpenRouter models response: {data}")
        return models

    def chat_json(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 16384,
        stream_meta: dict[str, Any] | None = None,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        attempts = max(1, max_attempts)
        for attempt in range(attempts):
            use_stream = stream_meta if attempt == 0 and stream_meta is not None else None
            attempt_temp = max(0.0, temperature - 0.05 * attempt)
            suffix = _JSON_SUFFIXES[min(attempt, len(_JSON_SUFFIXES) - 1)]
            try:
                raw = self.chat(
                    model_id,
                    system_prompt,
                    user_prompt + suffix,
                    temperature=attempt_temp,
                    max_tokens=max_tokens,
                    stream_meta=use_stream,
                )
                if not raw.strip():
                    raise ValueError("LLM response is empty")
                return parse_json_response(raw)
            except (json.JSONDecodeError, ValueError, OpenRouterError) as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    logger.warning(
                        "JSON chat_json attempt %d/%d failed for %s: %s",
                        attempt + 1,
                        attempts,
                        model_id,
                        exc,
                    )
                    continue
        if last_exc is not None:
            raise last_exc
        raise ValueError("LLM JSON response is empty")


def parse_json_response(text: str | None) -> dict[str, Any]:
    if text is None:
        raise ValueError("LLM response is empty")
    text = str(text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            last_error = exc
    if last_error is not None:
        repaired = _repair_truncated_json(text)
        if repaired is not None:
            logger.warning(
                "Recovered a truncated JSON response (%s); parsed the partial payload",
                last_error,
            )
            return repaired
        salvaged = _salvage_json_object(text)
        if salvaged is not None:
            return salvaged
        raise last_error
    raise ValueError("LLM JSON response must be an object")


def _insert_missing_commas(text: str) -> str:
    """Insert commas omitted between JSON values/keys (a common LLM mistake).

    Handles patterns like ``}\\n  "next"`` or ``]\\n  {`` where a comma is
    required but missing. String contents are left untouched.
    """
    out: list[str] = []
    stack: list[str] = []
    in_string = False
    escape = False
    # None | "key" | "colon" | "value" | "literal" | "comma_or_end"
    expecting: str | None = None

    i = 0
    while i < len(text):
        ch = text[i]

        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
                expecting = "colon" if expecting == "key" else "comma_or_end"
            i += 1
            continue

        if expecting == "literal":
            if ch.isalnum() or ch in ".-+":
                out.append(ch)
                i += 1
                continue
            expecting = "comma_or_end"

        if ch.isspace():
            out.append(ch)
            i += 1
            continue

        if expecting == "colon":
            out.append(ch)
            if ch == ":":
                expecting = "value"
            i += 1
            continue

        if expecting == "comma_or_end" and ch not in ",}]":
            out.append(",")

        if ch == '"':
            in_string = True
            out.append(ch)
            if stack and stack[-1] == "{" and expecting != "value":
                expecting = "key"
            else:
                expecting = "value"
            i += 1
            continue

        if ch in "{[":
            stack.append(ch)
            out.append(ch)
            expecting = "key" if ch == "{" else "value"
            i += 1
            continue

        if ch in "}]":
            if stack:
                stack.pop()
            out.append(ch)
            expecting = "comma_or_end"
            i += 1
            continue

        if ch == ",":
            out.append(ch)
            expecting = "key" if stack and stack[-1] == "{" else "value"
            i += 1
            continue

        if ch == ":":
            out.append(ch)
            expecting = "value"
            i += 1
            continue

        # Start of number / true / false / null
        out.append(ch)
        expecting = "literal"
        i += 1

    return "".join(out)


def _close_json_containers(candidate: str, *, drop_dangling_key: bool = False) -> str:
    """Close dangling strings and unclosed {{ }} / [[ ]] in a JSON prefix."""
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in candidate:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()

    trimmed = candidate.rstrip()
    if in_string:
        # Odd trailing backslash would escape our closing quote.
        n = 0
        for ch in reversed(trimmed):
            if ch != "\\":
                break
            n += 1
        if n % 2 == 1:
            trimmed += "\\"
        trimmed += '"'

    trimmed = trimmed.rstrip()
    if trimmed.endswith(","):
        trimmed = trimmed[:-1].rstrip()
    elif trimmed.endswith(":"):
        trimmed += " null"

    if drop_dangling_key:
        # Only when requested: a trailing `"key"` with no value (object context).
        dangling = re.sub(r',\s*"(?:\\.|[^"\\])*"\s*$', "", trimmed)
        if dangling != trimmed:
            return _close_json_containers(dangling, drop_dangling_key=False)

    for opener in reversed(stack):
        trimmed += "}" if opener == "{" else "]"
    return trimmed


def _try_load_repaired(candidate: str) -> dict[str, Any] | None:
    for drop_dangling_key in (False, True):
        try:
            parsed = json.loads(
                _close_json_containers(candidate, drop_dangling_key=drop_dangling_key)
            )
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _repair_truncated_json(text: str) -> dict[str, Any] | None:
    """Best-effort repair of malformed or truncated LLM JSON objects.

    Handles:
    - truncation mid-string / with unclosed braces
    - missing commas between properties (``}\\n  "key"``)
    - walking back to the longest prefix that closes cleanly
    """
    start = text.find("{")
    if start == -1:
        return None
    buf = text[start:]

    variants = [buf]
    with_commas = _insert_missing_commas(buf)
    if with_commas != buf:
        variants.append(with_commas)

    # Prefer repairing the full payload (including comma fixes) before walking
    # back, so a missing comma after a complete object is not mistaken for a
    # clean truncation point.
    for variant in variants:
        parsed = _try_load_repaired(variant)
        if parsed is not None:
            return parsed

    for variant in variants:
        cuts = 0
        for idx in range(len(variant) - 1, 0, -1):
            ch = variant[idx]
            if ch not in "}]":
                continue
            if _json_index_in_string(variant, idx):
                continue
            parsed = _try_load_repaired(variant[: idx + 1])
            if parsed is not None:
                return parsed
            cuts += 1
            if cuts >= 32:
                break
    return None


def _json_index_in_string(text: str, index: int) -> bool:
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if i > index:
            break
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
    return in_string


def _salvage_json_object(text: str) -> dict[str, Any] | None:
    winner_match = re.search(r'"winner"\s*:\s*"(?P<winner>[AB])"', text, re.IGNORECASE)
    if winner_match is None:
        return None
    rationale_match = re.search(
        r'"rationale"\s*:\s*"(?P<rationale>(?:\\.|[^"\\])*)"',
        text,
        re.DOTALL,
    )
    return {
        "winner": winner_match.group("winner").upper(),
        "rationale": rationale_match.group("rationale") if rationale_match else "",
    }
