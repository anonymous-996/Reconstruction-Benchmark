"""Extract ground-truth research ideas from seed papers for reconstruction evaluation."""

from __future__ import annotations

from ai_professor.agents.prompts import GROUND_TRUTH_EXTRACTOR_SYSTEM
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.schemas import PaperRecord, ResearchIdea


class GroundTruthExtractor:
    def __init__(self, llm: OpenRouterClient, model_id: str) -> None:
        self._llm = llm
        self._model_id = model_id

    def extract(self, paper: PaperRecord) -> ResearchIdea:
        abstract = paper.abstract.strip() or "(No abstract available.)"
        prompt = f"""Seed paper title:
{paper.title.strip()}

Abstract:
{abstract}

Return JSON:
{{
  "title": "...",
  "summary": "...",
  "problem_gap": "...",
  "proposed_approach": "...",
  "expected_contribution": "..."
}}"""
        data = self._llm.chat_json(
            self._model_id,
            GROUND_TRUTH_EXTRACTOR_SYSTEM,
            prompt,
            stream_meta={
                "model": "ground-truth",
                "phase": "ground_truth_extraction",
                "label": "Extracting ground-truth research idea",
            },
        )
        return ResearchIdea.model_validate(data)
