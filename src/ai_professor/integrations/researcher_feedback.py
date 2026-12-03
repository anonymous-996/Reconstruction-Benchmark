"""Structured feedback from external research execution systems (e.g. AI-Researcher)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ExecutionEvidence(BaseModel):
  """One idea's execution outcome."""

  idea_id: str = ""
  title: str = ""
  hypothesis: str = ""
  delivered: bool = False
  faithfulness_verdict: str | None = None
  results_md: str = ""
  trajectory_excerpt: str = ""


class ResearcherFeedback(BaseModel):
  """Structured payload that can be embedded in user_prompt or passed to the pipeline."""

  research_question: str
  trigger_reason: str = ""
  generation: int = 0
  evidence: list[ExecutionEvidence] = Field(default_factory=list)

  def to_user_prompt(self) -> str:
    lines = [
      "# Structured execution feedback",
      f"Research question: {self.research_question}",
      f"Trigger: {self.trigger_reason}",
      f"Generation: {self.generation}",
      "",
    ]
    for ev in self.evidence:
      lines.extend([
        f"## {ev.idea_id}: {ev.title}",
        f"Hypothesis: {ev.hypothesis}",
        f"Delivered: {ev.delivered}",
        f"Faithfulness: {ev.faithfulness_verdict or 'n/a'}",
      ])
      if ev.results_md:
        lines.append(f"Results:\n{ev.results_md[:8000]}")
      if ev.trajectory_excerpt:
        lines.append(f"Trajectory:\n{ev.trajectory_excerpt[:12000]}")
      lines.append("")
    lines.append(
      "Propose new research ideas that learn from this evidence and address the gaps."
    )
    return "\n".join(lines)
