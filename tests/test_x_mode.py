"""Tests for X-mode thread composition helpers."""

from __future__ import annotations

from ai_professor.agents.x_thread import (
    X_THREAD_CHAR_LIMIT,
    X_THREAD_POST_COUNT,
    build_x_thread,
    enforce_char_limits,
)
from ai_professor.jobs.run_layout import category_for_run
from ai_professor.models.enums import EvaluationMode, InputMode, normalize_evaluation_mode
from ai_professor.models.schemas import PipelineResult, ResearchIdea, XPost, XThread


def test_normalize_evaluation_mode_accepts_x() -> None:
    assert normalize_evaluation_mode("x") == EvaluationMode.X
    assert normalize_evaluation_mode(EvaluationMode.X) == EvaluationMode.X
    assert normalize_evaluation_mode(None) == EvaluationMode.DEFAULT


def test_category_for_run_x_mode() -> None:
    assert (
        category_for_run(input_mode=InputMode.GENERATION, evaluation_mode=EvaluationMode.X)
        == "generation/x"
    )


def test_enforce_char_limits_truncates() -> None:
    long_text = "a" * (X_THREAD_CHAR_LIMIT + 40)
    posts = [
        XPost(index=1, text=long_text, role="context"),
        XPost(index=2, text="short idea", role="idea"),
        XPost(index=3, text="why and how", role="why_how"),
    ]
    limited = enforce_char_limits(posts)
    assert len(limited) == X_THREAD_POST_COUNT
    assert len(limited[0].text) == X_THREAD_CHAR_LIMIT
    assert limited[0].text.endswith("…")
    assert limited[1].text == "short idea"


def test_build_x_thread_counts_characters() -> None:
    thread = build_x_thread(
        [
            XPost(index=1, text="Seed paper showed X.", role="context"),
            XPost(index=2, text="We propose Y.", role="idea"),
            XPost(index=3, text="It matters because Z.", role="why_how"),
        ]
    )
    assert isinstance(thread, XThread)
    assert len(thread.posts) == 3
    assert thread.character_counts == [len(p.text) for p in thread.posts]
    assert thread.char_limit == X_THREAD_CHAR_LIMIT


def test_pipeline_result_accepts_x_thread() -> None:
    idea = ResearchIdea(
        title="Test idea",
        summary="A summary",
        problem_gap="gap",
        proposed_approach="approach",
        expected_contribution="contribution",
    )
    thread = build_x_thread(
        [
            XPost(index=1, text="context", role="context"),
            XPost(index=2, text="idea", role="idea"),
            XPost(index=3, text="why", role="why_how"),
        ]
    )
    result = PipelineResult(
        seed_paper_id="p1",
        sessions=[],
        candidate_pool=[],
        tournament_matches=[],
        evaluation_mode=EvaluationMode.X,
        x_thread=thread,
    )
    assert result.evaluation_mode == EvaluationMode.X
    assert result.x_thread is not None
    assert result.x_thread.posts[1].text == "idea"
    dumped = result.model_dump(mode="json")
    assert dumped["x_thread"]["posts"][0]["role"] == "context"
    assert idea.title == "Test idea"


def test_x_thread_composer_retries_then_enforces_limit() -> None:
    class _FakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat_json(self, model_id, system, prompt, stream_meta=None):
            self.calls += 1
            if self.calls == 1:
                return {
                    "posts": [
                        {"index": 1, "role": "context", "text": "c" * 320},
                        {"index": 2, "role": "idea", "text": "idea text"},
                        {"index": 3, "role": "why_how", "text": "why text"},
                    ]
                }
            return {
                "posts": [
                    {"index": 1, "role": "context", "text": "still " + ("c" * 300)},
                    {"index": 2, "role": "idea", "text": "idea text"},
                    {"index": 3, "role": "why_how", "text": "why text"},
                ]
            }

    from ai_professor.agents.x_thread import XThreadComposer

    llm = _FakeLLM()
    composer = XThreadComposer(llm, "test/model", slot="gpt")  # type: ignore[arg-type]
    idea = ResearchIdea(
        title="T",
        summary="S",
        problem_gap="g",
        proposed_approach="a",
        expected_contribution="c",
    )
    thread = composer.compose(seed_title="Seed", seed_abstract="Abstract", idea=idea)
    assert llm.calls == 2
    assert len(thread.posts) == 3
    assert all(len(post.text) <= X_THREAD_CHAR_LIMIT for post in thread.posts)
    assert thread.posts[0].text.endswith("…")

