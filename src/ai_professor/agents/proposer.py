"""Proposer agent."""

from __future__ import annotations

from ai_professor.agents.prompts import PROPOSER_SYSTEM, RECONSTRUCTOR_SYSTEM
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.schemas import DefenseReport, PaperRecord, PlausibleIdea, ResearchIdea
from ai_professor.search.agent import SearchAgent


def _format_user_direction(user_prompt: str | None) -> str:
    if not user_prompt or not user_prompt.strip():
        return ""
    return f"""
User direction:
{user_prompt.strip()}

Incorporate this user direction when identifying gaps and proposing the research idea. Prioritize problems and approaches aligned with the user's stated interests, while still ensuring substantive novelty and feasibility.
"""


class ProposerAgent:
    def __init__(
        self,
        llm: OpenRouterClient,
        model_id: str,
        search: SearchAgent | None = None,
        *,
        slot: str = "",
    ) -> None:
        self._llm = llm
        self._model_id = model_id
        self._search = search
        self._slot = slot

    def _stream_meta(self, phase: str, label: str) -> dict[str, str]:
        return {
            "model": self._slot or self._model_id.split("/")[-1],
            "phase": phase,
            "label": label,
        }

    def generate_idea(
        self,
        seed_paper: PaperRecord,
        similar_work: list[PaperRecord],
        *,
        user_prompt: str | None = None,
    ) -> ResearchIdea:
        user_direction = _format_user_direction(user_prompt)
        if seed_paper.source == "multi":
            seed_block = f"Seed papers:\n{seed_paper.abstract}"
            task_intro = (
                "1. Synthesize what these seed papers collectively enable and where the combined gap is.\n"
                "2. Propose ONE research idea that builds on the seed papers together"
            )
        else:
            seed_block = (
                f"Seed paper:\n[{seed_paper.paper_id}] {seed_paper.title}\n"
                f"Abstract: {seed_paper.abstract}"
            )
            task_intro = (
                "1. Identify what the field has already done and where the gap is.\n"
                "2. Propose ONE research idea targeting that gap"
            )
        prompt = f"""{seed_block}

Retrieved similar work:
{SearchAgent.format_evidence_block(similar_work)}
{user_direction}
Task:
{task_intro}, informed by the user direction when provided.

Return JSON:
{{
  "title": "...",
  "summary": "...",
  "problem_gap": "...",
  "proposed_approach": "...",
  "key_dependencies": [
    {{"name": "method/dataset/tool", "horizon": "short-term|medium-term|long-term"}}
  ],
  "expected_contribution": "..."
}}"""
        data = self._llm.chat_json(
            self._model_id,
            PROPOSER_SYSTEM,
            prompt,
            stream_meta=self._stream_meta("idea_generation", "Generating research idea"),
        )
        return ResearchIdea.model_validate(data)

    def generate_successor_idea(
        self,
        *,
        target_paper: PaperRecord | None,
        selected_proxy: PlausibleIdea,
        reference_corpus: list[PaperRecord],
        similar_work: list[PaperRecord],
        user_prompt: str | None = None,
    ) -> ResearchIdea:
        user_direction = _format_user_direction(user_prompt)
        target_block = "Seed paper: (not provided)"
        if target_paper is not None:
            target_block = (
                f"Seed paper:\n[{target_paper.paper_id}] {target_paper.title}\n"
                f"Abstract: {target_paper.abstract}"
            )
        proxy_block = f"""Hypothesized target idea (reference-grounded proxy, not ground truth):
{selected_proxy.model_dump_json(indent=2)}"""
        prompt = f"""{target_block}

{proxy_block}

Reference corpus (citation landscape):
{SearchAgent.format_evidence_block(reference_corpus)}

Retrieved similar work (supplemental search):
{SearchAgent.format_evidence_block(similar_work)}
{user_direction}
Task:
1. Treat the seed paper and hypothesized proxy as the intellectual starting point.
2. Identify the residual gap beyond this work and its reference landscape.
3. Propose ONE successor research idea — the next step worth pursuing.

Return JSON:
{{
  "title": "...",
  "summary": "...",
  "problem_gap": "...",
  "proposed_approach": "...",
  "key_dependencies": [
    {{"name": "method/dataset/tool", "horizon": "short-term|medium-term|long-term"}}
  ],
  "expected_contribution": "..."
}}"""
        data = self._llm.chat_json(
            self._model_id,
            PROPOSER_SYSTEM,
            prompt,
            stream_meta=self._stream_meta(
                "successor_idea_generation",
                "Generating successor research idea",
            ),
        )
        return ResearchIdea.model_validate(data)

    def defend_or_revise(
        self,
        idea: ResearchIdea,
        reviewer_payload: str,
        search_evidence: list[PaperRecord],
        *,
        user_prompt: str | None = None,
    ) -> DefenseReport:
        user_direction = _format_user_direction(user_prompt)
        prompt = f"""Current idea (revision {idea.revision}):
{idea.model_dump_json(indent=2)}

Reviewer evaluations:
{reviewer_payload}

Search evidence:
{SearchAgent.format_evidence_block(search_evidence)}
{user_direction}
Task:
- Rebut with explicit references to evidence IDs.
- Accept valid critiques and revise the idea when needed.

Return JSON:
{{
  "accepted_critiques": ["..."],
  "rebuttals": ["..."],
  "revised_idea": {{
    "title": "...",
    "summary": "...",
    "problem_gap": "...",
    "proposed_approach": "...",
    "key_dependencies": [
      {{"name": "...", "horizon": "short-term|medium-term|long-term"}}
    ],
    "expected_contribution": "...",
    "revision": {idea.revision + 1}
  }}
}}"""
        data = self._llm.chat_json(
            self._model_id,
            PROPOSER_SYSTEM,
            prompt,
            stream_meta=self._stream_meta("defense", f"Defense round (revision {idea.revision})"),
        )
        report = DefenseReport.model_validate(data)
        if report.revised_idea is not None:
            report.revised_idea.revision = idea.revision + 1
        return report

    def revise_reconstruction_hypothesis(
        self,
        idea: ResearchIdea,
        reviewer_payload: str,
        reference_block: str,
    ) -> DefenseReport:
        """Revise a reconstruction hypothesis using refs-only critiques (no web search)."""
        prompt = f"""Current hypothesis (revision {idea.revision}):
{idea.model_dump_json(indent=2)}

Reviewer critiques (reconstruction fit, refs-only):
{reviewer_payload}

Anonymous reference corpus (ONLY evidence allowed):
{reference_block}

Task:
- Accept valid critiques that improve fit to the reference landscape.
- Revise the hypothesis to be better grounded in the supplied anonymous refs.
- Do NOT invent citations beyond the supplied ref IDs.
- Do NOT optimize for novelty against prior work; optimize for reconstruction fit.

Return JSON:
{{
  "accepted_critiques": ["..."],
  "rebuttals": ["..."],
  "revised_idea": {{
    "title": "...",
    "summary": "...",
    "problem_gap": "...",
    "proposed_approach": "...",
    "key_dependencies": [
      {{"name": "...", "horizon": "short-term|medium-term|long-term"}}
    ],
    "expected_contribution": "...",
    "revision": {idea.revision + 1}
  }}
}}"""
        data = self._llm.chat_json(
            self._model_id,
            RECONSTRUCTOR_SYSTEM,
            prompt,
            stream_meta=self._stream_meta(
                "reconstruction_revise",
                f"Reconstruction revise (revision {idea.revision})",
            ),
        )
        report = DefenseReport.model_validate(data)
        if report.revised_idea is not None:
            report.revised_idea.revision = idea.revision + 1
        return report
