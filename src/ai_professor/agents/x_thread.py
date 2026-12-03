"""Compose a faithful 3-post X thread from a research idea."""

from __future__ import annotations

from ai_professor.agents.prompts import X_THREAD_COMPOSER_SYSTEM
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.schemas import ResearchIdea, XPost, XThread

X_THREAD_POST_COUNT = 3
X_THREAD_CHAR_LIMIT = 280
X_THREAD_ROLES: tuple[str, ...] = ("context", "idea", "why_how")


def _char_len(text: str) -> int:
    return len(text)


def _truncate(text: str, limit: int = X_THREAD_CHAR_LIMIT) -> str:
    text = text.strip()
    if _char_len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1].rstrip() + "…"


def _posts_within_limit(posts: list[XPost], *, limit: int = X_THREAD_CHAR_LIMIT) -> bool:
    return len(posts) == X_THREAD_POST_COUNT and all(
        _char_len(post.text) <= limit and bool(post.text.strip()) for post in posts
    )


def _normalize_posts(raw_posts: object) -> list[XPost]:
    if not isinstance(raw_posts, list):
        return []
    posts: list[XPost] = []
    for index, role in enumerate(X_THREAD_ROLES, start=1):
        text = ""
        if index - 1 < len(raw_posts):
            item = raw_posts[index - 1]
            if isinstance(item, dict):
                text = str(item.get("text") or "").strip()
                role = str(item.get("role") or role).strip() or role
            elif item is not None:
                text = str(item).strip()
        posts.append(XPost(index=index, text=text, role=role))
    return posts


def enforce_char_limits(posts: list[XPost], *, limit: int = X_THREAD_CHAR_LIMIT) -> list[XPost]:
    return [
        XPost(index=post.index, text=_truncate(post.text, limit), role=post.role)
        for post in posts
    ]


def build_x_thread(posts: list[XPost], *, char_limit: int = X_THREAD_CHAR_LIMIT) -> XThread:
    normalized = enforce_char_limits(posts, limit=char_limit)
    return XThread(
        posts=normalized,
        character_counts=[_char_len(post.text) for post in normalized],
        char_limit=char_limit,
    )


class XThreadComposer:
    """LLM helper that turns a gate-passing idea into a 3-post X thread."""

    def __init__(self, llm: OpenRouterClient, model_id: str, *, slot: str = "") -> None:
        self._llm = llm
        self._model_id = model_id
        self._slot = slot

    def _stream_meta(self, label: str) -> dict[str, str]:
        return {
            "model": self._slot or self._model_id.split("/")[-1],
            "phase": "x_thread",
            "label": label,
        }

    def _prompt(
        self,
        *,
        seed_title: str,
        seed_abstract: str,
        idea: ResearchIdea,
        rewrite_note: str = "",
    ) -> str:
        rewrite_block = f"\nRevision note:\n{rewrite_note.strip()}\n" if rewrite_note.strip() else ""
        return f"""Seed paper:
Title: {seed_title}
Abstract: {seed_abstract}

Research idea (already passed novelty + feasibility review):
Title: {idea.title}
Summary: {idea.summary}
Problem gap: {idea.problem_gap}
Proposed approach: {idea.proposed_approach}
Expected contribution: {idea.expected_contribution}
{rewrite_block}
Task:
Write exactly {X_THREAD_POST_COUNT} X posts for a scientific audience.
Each post must be ≤ {X_THREAD_CHAR_LIMIT} characters.
Stay faithful; do not add controversy or bets.

Return JSON:
{{
  "posts": [
    {{"index": 1, "role": "context", "text": "..."}},
    {{"index": 2, "role": "idea", "text": "..."}},
    {{"index": 3, "role": "why_how", "text": "..."}}
  ]
}}"""

    def compose(
        self,
        *,
        seed_title: str,
        seed_abstract: str,
        idea: ResearchIdea,
    ) -> XThread:
        data = self._llm.chat_json(
            self._model_id,
            X_THREAD_COMPOSER_SYSTEM,
            self._prompt(
                seed_title=seed_title,
                seed_abstract=seed_abstract,
                idea=idea,
            ),
            stream_meta=self._stream_meta("Composing X thread"),
        )
        posts = _normalize_posts(data.get("posts") if isinstance(data, dict) else None)
        if _posts_within_limit(posts):
            return build_x_thread(posts)

        over_limit = [
            f"post {post.index} is {_char_len(post.text)} chars"
            for post in posts
            if _char_len(post.text) > X_THREAD_CHAR_LIMIT or not post.text.strip()
        ]
        rewrite_note = (
            "Shorten every over-limit or empty post. Keep the same three roles and scientific meaning. "
            + ("Issues: " + "; ".join(over_limit) if over_limit else "")
        )
        rewritten = self._llm.chat_json(
            self._model_id,
            X_THREAD_COMPOSER_SYSTEM,
            self._prompt(
                seed_title=seed_title,
                seed_abstract=seed_abstract,
                idea=idea,
                rewrite_note=rewrite_note,
            ),
            stream_meta=self._stream_meta("Shortening X thread"),
        )
        posts = _normalize_posts(rewritten.get("posts") if isinstance(rewritten, dict) else None)
        return build_x_thread(posts)
