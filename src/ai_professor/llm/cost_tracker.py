"""Per-model token cost tracking and budget pause/approve gates."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ai_professor.jobs.exceptions import RunCancelledError


def parse_pricing_rate(value: object) -> float:
    """OpenRouter pricing values are USD per token (string or number)."""
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def estimate_cost_usd(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    pricing: dict[str, Any] | None,
    reported_cost: float | None = None,
) -> float:
    if reported_cost is not None and reported_cost >= 0:
        return float(reported_cost)
    if not pricing:
        return 0.0
    prompt_rate = parse_pricing_rate(pricing.get("prompt"))
    completion_rate = parse_pricing_rate(pricing.get("completion"))
    return max(0.0, prompt_tokens) * prompt_rate + max(0.0, completion_tokens) * completion_rate


@dataclass
class ModelSpend:
    model_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    call_count: int = 0
    budget_usd: float = 1.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def remaining_usd(self) -> float:
        return self.budget_usd - self.cost_usd

    @property
    def over_budget(self) -> bool:
        return self.cost_usd > self.budget_usd + 1e-12

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "call_count": self.call_count,
            "budget_usd": round(self.budget_usd, 6),
            "remaining_usd": round(self.remaining_usd, 6),
            "over_budget": self.over_budget,
        }


OnUpdate = Callable[[dict[str, Any]], None]
OnWaiting = Callable[[dict[str, Any]], None]
ShouldCancel = Callable[[], bool]


@dataclass
class CostTracker:
    """Accumulate OpenRouter usage per model and pause when a budget is exceeded."""

    per_model_budget_usd: float = 1.0
    pricing_by_model: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    on_update: OnUpdate | None = None
    on_waiting: OnWaiting | None = None
    should_cancel: ShouldCancel | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _approval: threading.Event = field(default_factory=threading.Event, repr=False)
    _spend: dict[str, ModelSpend] = field(default_factory=dict, repr=False)
    _waiting_model_id: str | None = None
    _closed: bool = False

    def __post_init__(self) -> None:
        if self.per_model_budget_usd < 0:
            raise ValueError("per_model_budget_usd must be >= 0")
        # Start unlocked so the first wait does not pass spuriously.
        self._approval.set()

    def set_pricing(self, model_id: str, pricing: dict[str, Any] | None) -> None:
        with self._lock:
            self.pricing_by_model[model_id] = pricing

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            models = [item.to_dict() for item in sorted(self._spend.values(), key=lambda m: -m.cost_usd)]
            total_cost = sum(item.cost_usd for item in self._spend.values())
            total_prompt = sum(item.prompt_tokens for item in self._spend.values())
            total_completion = sum(item.completion_tokens for item in self._spend.values())
            return {
                "per_model_budget_usd": self.per_model_budget_usd,
                "total_cost_usd": round(total_cost, 6),
                "total_prompt_tokens": total_prompt,
                "total_completion_tokens": total_completion,
                "total_tokens": total_prompt + total_completion,
                "waiting_model_id": self._waiting_model_id,
                "models": models,
            }

    def _ensure_model(self, model_id: str) -> ModelSpend:
        mid = (model_id or "").strip() or "unknown"
        item = self._spend.get(mid)
        if item is None:
            item = ModelSpend(model_id=mid, budget_usd=float(self.per_model_budget_usd))
            self._spend[mid] = item
        return item

    def record_usage(
        self,
        model_id: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float | None = None,
        pricing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        mid = (model_id or "").strip() or "unknown"
        with self._lock:
            if pricing is not None:
                self.pricing_by_model[mid] = pricing
            resolved_pricing = pricing if pricing is not None else self.pricing_by_model.get(mid)
            added_cost = estimate_cost_usd(
                prompt_tokens=int(prompt_tokens or 0),
                completion_tokens=int(completion_tokens or 0),
                pricing=resolved_pricing,
                reported_cost=cost_usd,
            )
            item = self._ensure_model(mid)
            item.prompt_tokens += max(0, int(prompt_tokens or 0))
            item.completion_tokens += max(0, int(completion_tokens or 0))
            item.cost_usd += added_cost
            item.call_count += 1
            over = item.over_budget
            snap = self.snapshot()
            usage_payload = {
                "model_id": mid,
                "prompt_tokens": max(0, int(prompt_tokens or 0)),
                "completion_tokens": max(0, int(completion_tokens or 0)),
                "cost_usd": round(added_cost, 6),
                "model_cost_usd": round(item.cost_usd, 6),
                "model_budget_usd": round(item.budget_usd, 6),
                "over_budget": over,
                "spend": snap,
            }

        if self.on_update is not None:
            self.on_update(usage_payload)

        if over:
            self._wait_for_approval(mid, usage_payload)
        return usage_payload

    def _wait_for_approval(self, model_id: str, usage_payload: dict[str, Any]) -> None:
        with self._lock:
            self._waiting_model_id = model_id
            self._approval.clear()
        if self.on_waiting is not None:
            self.on_waiting(usage_payload)
        while True:
            if self._closed:
                raise RunCancelledError("Run cancelled while waiting for budget approval")
            if self.should_cancel and self.should_cancel():
                raise RunCancelledError("Run cancelled while waiting for budget approval")
            if self._approval.wait(timeout=0.5):
                with self._lock:
                    item = self._spend.get(model_id)
                    # Still over after a no-op approval? Keep waiting.
                    if item is None or not item.over_budget:
                        self._waiting_model_id = None
                        return
                    self._approval.clear()
                if self.on_waiting is not None:
                    self.on_waiting(self.snapshot() | {"model_id": model_id, "over_budget": True})

    def approve(
        self,
        *,
        model_id: str | None = None,
        raise_budget_by_usd: float | None = None,
        set_budget_usd: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            target = model_id or self._waiting_model_id
            if not target:
                # Approve all currently over-budget models by bumping budget.
                targets = [m.model_id for m in self._spend.values() if m.over_budget]
            else:
                targets = [target]
            for mid in targets:
                item = self._ensure_model(mid)
                if set_budget_usd is not None:
                    item.budget_usd = max(float(set_budget_usd), item.cost_usd)
                else:
                    bump = float(self.per_model_budget_usd if raise_budget_by_usd is None else raise_budget_by_usd)
                    if bump < 0:
                        bump = 0.0
                    # Ensure continuing is possible: at least cover current spend + bump.
                    item.budget_usd = max(item.budget_usd, item.cost_usd) + bump
            self._waiting_model_id = None
            snap = self.snapshot()
            self._approval.set()
        return snap

    def close(self) -> None:
        self._closed = True
        self._approval.set()
