"""Reference-grounded hypothesis generator (Step A)."""

from __future__ import annotations

from ai_professor.agents.prompts import RECONSTRUCTOR_SYSTEM
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.schemas import PlausibleIdea, ReconstructionResult, ReferenceContext
from ai_professor.search.references import anonymous_reference_block


class IdeaReconstructor:
    HYPOTHESIS_COUNT = 5

    def __init__(
        self,
        llm: OpenRouterClient,
        model_id: str,
        *,
        slot: str = "",
    ) -> None:
        self._llm = llm
        self._model_id = model_id
        self._slot = slot

    def _stream_meta(self, phase: str, label: str) -> dict[str, str]:
        return {
            "model": self._slot or self._model_id.split("/")[-1],
            "phase": phase,
            "label": label,
        }

    def generate_hypotheses(self, context: ReferenceContext) -> ReconstructionResult:
        reference_block = anonymous_reference_block(context)
        prompt = f"""Reference corpus (anonymous IDs only — pre-seed publication literature):
{reference_block}

Task:
Generate exactly {self.HYPOTHESIS_COUNT} distinct plausible research ideas that a paper citing this reference landscape might have pursued.
Each idea MAY resemble the real target paper's contribution, but none is guaranteed to be correct.
Ground every claim in the supplied references using anonymous ref IDs only.
Do not invent citations or reference metadata beyond what is provided.

Return JSON:
{{
  "hypotheses": [
    {{
      "title": "...",
      "summary": "...",
      "problem_gap": "...",
      "proposed_approach": "...",
      "key_dependencies": [
        {{"name": "method/dataset/tool", "horizon": "short-term|medium-term|long-term"}}
      ],
      "expected_contribution": "...",
      "support_refs": ["ref-001", "ref-002"],
      "plausibility": "high|medium|low",
      "unsupported_claims": ["..."]
    }}
  ],
  "selection_rationale": "Why the selected proxy best fits the reference landscape"
}}"""
        data = self._llm.chat_json(
            self._model_id,
            RECONSTRUCTOR_SYSTEM,
            prompt,
            stream_meta=self._stream_meta(
                "hypothesis_generation",
                "Generating reference-grounded hypotheses",
            ),
        )
        hypotheses = [PlausibleIdea.model_validate(item) for item in data.get("hypotheses", [])]
        if len(hypotheses) < 1:
            raise ValueError("Reconstructor returned no hypotheses")
        selected_proxy = max(
            hypotheses,
            key=lambda item: (
                {"high": 3, "medium": 2, "low": 1}.get(item.plausibility.lower(), 0),
                len(item.support_refs),
            ),
        )
        return ReconstructionResult(
            hypotheses=hypotheses[: self.HYPOTHESIS_COUNT],
            selected_proxy=selected_proxy,
            selection_rationale=str(data.get("selection_rationale") or ""),
        )
