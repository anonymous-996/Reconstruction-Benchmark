"""Single-idea adversarial debate cycle."""

from __future__ import annotations

import json
from typing import Callable

from ai_professor.agents.proposer import ProposerAgent
from ai_professor.agents.reviewer import (
    ReviewerAgent,
    aggregate_importance,
    any_challenge_upheld,
    passes_gate_votes,
)
from ai_professor.config import Settings
from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.participants import gate_vote_threshold
from ai_professor.models.schemas import (
    DebateRoundRecord,
    GateBallot,
    IdeaSessionResult,
    PaperRecord,
    PlausibleIdea,
    ReconstructionResult,
    ReferenceContext,
    ResearchIdea,
)
from ai_professor.pipeline.checkpoint import PartialSessionState
from ai_professor.search.agent import SearchAgent
from ai_professor.search.paper_identity import dedupe_paper_records
from ai_professor.search.references import merge_with_search_results


class IdeaCycleRunner:
    def __init__(
        self,
        settings: Settings,
        llm: OpenRouterClient,
        search: SearchAgent,
        audit: Callable[[str, dict], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._search = search
        self._audit = audit or (lambda _event, _payload: None)
        self._should_cancel = should_cancel

    def _check_cancelled(self) -> None:
        if self._should_cancel and self._should_cancel():
            raise RunCancelledError("Run cancelled by user")

    def run_session(
        self,
        *,
        proposer_slot: str,
        reviewer_slots: list[str],
        model_registry: dict[str, str],
        seed_paper: PaperRecord,
        user_prompt: str | None = None,
    ) -> IdeaSessionResult:
        proposer = ProposerAgent(
            self._llm,
            model_registry[proposer_slot],
            self._search,
            slot=proposer_slot,
        )
        reviewers = [
            ReviewerAgent(self._llm, model_registry[slot], slot)
            for slot in reviewer_slots
        ]

        seed_text = f"{seed_paper.title}\n{seed_paper.abstract}"
        self._check_cancelled()
        self._audit(
            "pipeline_progress",
            {
                "message": "Searching pre-cutoff literature (ArXiv / Semantic Scholar)",
                "proposer": proposer_slot,
                "phase": "novelty_search",
            },
        )
        similar_work = self._search.find_similar_work(seed_text=seed_text)
        self._check_cancelled()
        idea = proposer.generate_idea(seed_paper, similar_work, user_prompt=user_prompt)
        self._audit(
            "idea_generated",
            {
                "proposer": proposer_slot,
                "proposer_model": model_registry[proposer_slot],
                "idea": idea.model_dump(),
                "similar_work_count": len(similar_work),
            },
        )

        rounds: list[DebateRoundRecord] = []
        current_idea = idea

        review_concurrency = self._settings.generation_review_concurrency
        for round_index in range(1, self._settings.max_debate_rounds + 1):
            self._check_cancelled()
            (
                novelty_evidence,
                feasibility_evidence,
                importance_evidence,
                combined_evidence,
            ) = self._gather_round_evidence(
                seed_text=seed_text,
                seed_title=seed_paper.title,
                current_idea=current_idea,
            )

            reviewer_reports = self._run_reviewers_parallel(
                reviewers,
                current_idea,
                novelty_evidence,
                feasibility_evidence,
                importance_evidence,
                proposer_slot=proposer_slot,
                round_index=round_index,
                concurrency=review_concurrency,
            )
            self._audit(
                "review_round",
                {
                    "round": round_index,
                    "proposer": proposer_slot,
                    "reviewers": [slot for slot in reviewer_slots],
                    "report_count": len(reviewer_reports),
                },
            )

            early_stop = not any_challenge_upheld(reviewer_reports)
            defense = None
            if not early_stop and round_index < self._settings.max_debate_rounds:
                self._check_cancelled()
                defense = proposer.defend_or_revise(
                    current_idea,
                    json.dumps([report.model_dump() for report in reviewer_reports], indent=2),
                    combined_evidence,
                    user_prompt=user_prompt,
                )
                if defense.revised_idea is not None:
                    current_idea = defense.revised_idea
                self._audit(
                    "defense_round",
                    {
                        "round": round_index,
                        "proposer": proposer_slot,
                        "defense": defense.model_dump(),
                    },
                )

            rounds.append(
                DebateRoundRecord(
                    round_index=round_index,
                    idea_snapshot=current_idea,
                    search_evidence=combined_evidence,
                    reviewer_reports=reviewer_reports,
                    defense=defense,
                    early_stop=early_stop,
                )
            )
            if early_stop:
                break

        debate_summary = json.dumps(
            [round_record.model_dump() for round_record in rounds],
            indent=2,
        )
        gate_ballots = self._run_gate_ballots_parallel(
            reviewers,
            current_idea,
            debate_summary,
            proposer_slot=proposer_slot,
            concurrency=review_concurrency,
        )
        return self._finalize_session(
            proposer_slot=proposer_slot,
            reviewer_slots=reviewer_slots,
            seed_paper=seed_paper,
            initial_idea=idea,
            current_idea=current_idea,
            rounds=rounds,
            gate_ballots=gate_ballots,
            model_registry=model_registry,
        )

    def run_reference_session(
        self,
        *,
        proposer_slot: str,
        reviewer_slots: list[str],
        model_registry: dict[str, str],
        reference_context: ReferenceContext,
        reconstruction: ReconstructionResult,
        user_prompt: str | None = None,
    ) -> IdeaSessionResult:
        if reconstruction.selected_proxy is None:
            raise ValueError("Reference session requires a selected proxy hypothesis")

        proposer = ProposerAgent(
            self._llm,
            model_registry[proposer_slot],
            self._search,
            slot=proposer_slot,
        )
        reviewers = [
            ReviewerAgent(self._llm, model_registry[slot], slot)
            for slot in reviewer_slots
        ]

        seed_paper = self._reference_seed_paper(reference_context, reconstruction.selected_proxy)
        seed_text = self._reference_seed_text(seed_paper, reconstruction.selected_proxy)
        proxy = reconstruction.selected_proxy

        self._check_cancelled()
        similar_work = self._search.find_similar_work(
            seed_text=seed_text,
            idea_text=proxy.model_dump_json(),
        )
        self._check_cancelled()
        idea = proposer.generate_successor_idea(
            target_paper=reference_context.target_paper,
            selected_proxy=proxy,
            reference_corpus=reference_context.resolved_papers,
            similar_work=similar_work,
            user_prompt=user_prompt,
        )
        self._audit(
            "idea_generated",
            {
                "proposer": proposer_slot,
                "proposer_model": model_registry[proposer_slot],
                "idea": idea.model_dump(),
                "similar_work_count": len(similar_work),
                "input_mode": "reference_pipeline",
            },
        )

        rounds: list[DebateRoundRecord] = []
        current_idea = idea

        review_concurrency = self._settings.generation_review_concurrency
        for round_index in range(1, self._settings.max_debate_rounds + 1):
            self._check_cancelled()
            domain_text = seed_paper.title
            if reference_context.target_paper is not None:
                domain_text = reference_context.target_paper.title
            (
                novelty_evidence,
                feasibility_evidence,
                importance_evidence,
                combined_evidence,
            ) = self._gather_round_evidence(
                seed_text=seed_text,
                seed_title=domain_text,
                current_idea=current_idea,
                reference_context=reference_context,
            )

            reviewer_reports = self._run_reviewers_parallel(
                reviewers,
                current_idea,
                novelty_evidence,
                feasibility_evidence,
                importance_evidence,
                proposer_slot=proposer_slot,
                round_index=round_index,
                concurrency=review_concurrency,
            )
            self._audit(
                "review_round",
                {
                    "round": round_index,
                    "proposer": proposer_slot,
                    "reviewers": [slot for slot in reviewer_slots],
                    "report_count": len(reviewer_reports),
                },
            )

            early_stop = not any_challenge_upheld(reviewer_reports)
            defense = None
            if not early_stop and round_index < self._settings.max_debate_rounds:
                self._check_cancelled()
                defense = proposer.defend_or_revise(
                    current_idea,
                    json.dumps([report.model_dump() for report in reviewer_reports], indent=2),
                    combined_evidence,
                    user_prompt=user_prompt,
                )
                if defense.revised_idea is not None:
                    current_idea = defense.revised_idea
                self._audit(
                    "defense_round",
                    {
                        "round": round_index,
                        "proposer": proposer_slot,
                        "defense": defense.model_dump(),
                    },
                )

            rounds.append(
                DebateRoundRecord(
                    round_index=round_index,
                    idea_snapshot=current_idea,
                    search_evidence=combined_evidence,
                    reviewer_reports=reviewer_reports,
                    defense=defense,
                    early_stop=early_stop,
                )
            )
            if early_stop:
                break

        debate_summary = json.dumps(
            [round_record.model_dump() for round_record in rounds],
            indent=2,
        )
        gate_ballots = self._run_gate_ballots_parallel(
            reviewers,
            current_idea,
            debate_summary,
            proposer_slot=proposer_slot,
            concurrency=review_concurrency,
        )
        return self._finalize_session(
            proposer_slot=proposer_slot,
            reviewer_slots=reviewer_slots,
            seed_paper=seed_paper,
            initial_idea=idea,
            current_idea=current_idea,
            rounds=rounds,
            gate_ballots=gate_ballots,
            model_registry=model_registry,
        )

    def run_existing_hypothesis_session(
        self,
        *,
        proposer_slot: str,
        reviewer_slots: list[str],
        model_registry: dict[str, str],
        hypothesis: PlausibleIdea,
        reference_context: ReferenceContext | None = None,
        user_prompt: str | None = None,
        review_concurrency: int = 1,
    ) -> IdeaSessionResult:
        """Generation-style review/gate on an already-generated reconstruction hypothesis.

        Blind to the seed paper: search evidence is grounded in the hypothesis text
        and optional anonymous reference corpus only.
        """
        if not reviewer_slots:
            raise ValueError("At least one reviewer is required")

        proposer = ProposerAgent(
            self._llm,
            model_registry[proposer_slot],
            self._search,
            slot=proposer_slot,
        )
        reviewers = [
            ReviewerAgent(self._llm, model_registry[slot], slot)
            for slot in reviewer_slots
        ]

        seed_paper = PaperRecord(
            paper_id=f"recon-hyp-{proposer_slot}",
            title=hypothesis.title,
            abstract=hypothesis.summary,
            source="reconstruction_hypothesis",
        )
        seed_text = f"{hypothesis.title}\n{hypothesis.summary}\n{hypothesis.problem_gap}"
        initial_idea: ResearchIdea = hypothesis
        current_idea: ResearchIdea = hypothesis

        self._audit(
            "idea_generated",
            {
                "proposer": proposer_slot,
                "proposer_model": model_registry[proposer_slot],
                "idea": hypothesis.model_dump(),
                "input_mode": "multi_agent_reconstruction",
                "pre_generated": True,
            },
        )

        rounds: list[DebateRoundRecord] = []
        for round_index in range(1, self._settings.max_debate_rounds + 1):
            self._check_cancelled()
            (
                novelty_evidence,
                feasibility_evidence,
                importance_evidence,
                combined_evidence,
            ) = self._gather_round_evidence(
                seed_text=seed_text,
                seed_title=hypothesis.title,
                current_idea=current_idea,
                reference_context=reference_context,
            )

            reviewer_reports = self._run_reviewers_parallel(
                reviewers,
                current_idea,
                novelty_evidence,
                feasibility_evidence,
                importance_evidence,
                proposer_slot=proposer_slot,
                round_index=round_index,
                concurrency=review_concurrency,
            )
            self._audit(
                "review_round",
                {
                    "round": round_index,
                    "proposer": proposer_slot,
                    "reviewers": list(reviewer_slots),
                    "report_count": len(reviewer_reports),
                },
            )

            early_stop = not any_challenge_upheld(reviewer_reports)
            defense = None
            if not early_stop and round_index < self._settings.max_debate_rounds:
                self._check_cancelled()
                defense = proposer.defend_or_revise(
                    current_idea,
                    json.dumps([report.model_dump() for report in reviewer_reports], indent=2),
                    combined_evidence,
                    user_prompt=user_prompt,
                )
                if defense.revised_idea is not None:
                    revised = defense.revised_idea
                    if isinstance(hypothesis, PlausibleIdea):
                        current_idea = PlausibleIdea(
                            title=revised.title,
                            summary=revised.summary,
                            problem_gap=revised.problem_gap,
                            proposed_approach=revised.proposed_approach,
                            key_dependencies=revised.key_dependencies,
                            expected_contribution=revised.expected_contribution,
                            revision=revised.revision,
                            support_refs=hypothesis.support_refs,
                            plausibility=hypothesis.plausibility,
                            unsupported_claims=hypothesis.unsupported_claims,
                            origin_proposer=hypothesis.origin_proposer,
                            origin_proposer_model_id=hypothesis.origin_proposer_model_id,
                        )
                    else:
                        current_idea = revised
                self._audit(
                    "defense_round",
                    {
                        "round": round_index,
                        "proposer": proposer_slot,
                        "defense": defense.model_dump(),
                    },
                )

            rounds.append(
                DebateRoundRecord(
                    round_index=round_index,
                    idea_snapshot=current_idea,
                    search_evidence=combined_evidence,
                    reviewer_reports=reviewer_reports,
                    defense=defense,
                    early_stop=early_stop,
                )
            )
            if early_stop:
                break

        debate_summary = json.dumps(
            [round_record.model_dump() for round_record in rounds],
            indent=2,
        )
        gate_ballots = self._run_gate_ballots_parallel(
            reviewers,
            current_idea,
            debate_summary,
            proposer_slot=proposer_slot,
            concurrency=review_concurrency,
        )
        return self._finalize_session(
            proposer_slot=proposer_slot,
            reviewer_slots=reviewer_slots,
            seed_paper=seed_paper,
            initial_idea=initial_idea,
            current_idea=current_idea,
            rounds=rounds,
            gate_ballots=gate_ballots,
            model_registry=model_registry,
        )

    def _run_reviewers_parallel(
        self,
        reviewers: list[ReviewerAgent],
        idea: ResearchIdea,
        novelty_evidence: list,
        feasibility_evidence: list,
        importance_evidence: list,
        *,
        proposer_slot: str,
        round_index: int,
        concurrency: int,
    ) -> list:
        from concurrent.futures import ThreadPoolExecutor

        def _one(reviewer: ReviewerAgent):
            self._check_cancelled()
            return reviewer.review_round(
                idea,
                novelty_evidence,
                feasibility_evidence,
                importance_evidence,
            )

        workers = min(max(1, concurrency), len(reviewers))
        if workers <= 1:
            reports = [_one(reviewer) for reviewer in reviewers]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                reports = list(executor.map(_one, reviewers))

        for index, (reviewer, report) in enumerate(zip(reviewers, reports, strict=True), start=1):
            self._audit(
                "reviewer_report",
                {
                    "round": round_index,
                    "proposer": proposer_slot,
                    "reviewer": reviewer.slot,
                    "completed_count": index,
                    "total_reviewers": len(reviewers),
                    "report": report.model_dump(),
                },
            )
        return reports

    def _run_gate_ballots_parallel(
        self,
        reviewers: list[ReviewerAgent],
        idea: ResearchIdea,
        debate_summary: str,
        *,
        proposer_slot: str,
        concurrency: int,
    ) -> list[GateBallot]:
        from concurrent.futures import ThreadPoolExecutor

        def _one(reviewer: ReviewerAgent) -> GateBallot:
            self._check_cancelled()
            return reviewer.gate_ballot(idea, debate_summary)

        workers = min(max(1, concurrency), len(reviewers))
        if workers <= 1:
            ballots = [_one(reviewer) for reviewer in reviewers]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                ballots = list(executor.map(_one, reviewers))

        for index, (reviewer, ballot) in enumerate(zip(reviewers, ballots, strict=True), start=1):
            self._audit(
                "gate_ballot",
                {
                    "proposer": proposer_slot,
                    "reviewer": reviewer.slot,
                    "completed_count": index,
                    "total_reviewers": len(reviewers),
                    "ballot": ballot.model_dump(),
                },
            )
        return ballots

    @staticmethod
    def _reference_seed_paper(
        context: ReferenceContext,
        proxy: PlausibleIdea,
    ) -> PaperRecord:
        if context.target_paper is not None:
            return context.target_paper
        return PaperRecord(
            paper_id="reference-proxy",
            title=proxy.title,
            abstract=proxy.summary,
            source="reference_proxy",
        )

    @staticmethod
    def _reference_seed_text(seed_paper: PaperRecord, proxy: PlausibleIdea) -> str:
        return (
            f"{seed_paper.title}\n{seed_paper.abstract}\n"
            f"{proxy.problem_gap}\n{proxy.proposed_approach}"
        )

    def resume_session(
        self,
        partial: PartialSessionState,
        *,
        model_registry: dict[str, str],
        seed_paper: PaperRecord,
    ) -> IdeaSessionResult:
        if partial.phase == "debate":
            return self.run_session(
                proposer_slot=partial.proposer,
                reviewer_slots=partial.reviewers,
                model_registry=model_registry,
                seed_paper=seed_paper,
            )

        reviewers = [
            ReviewerAgent(self._llm, model_registry[slot], slot)
            for slot in partial.reviewers
        ]
        debate_summary = json.dumps(
            [round_record.model_dump() for round_record in partial.rounds],
            indent=2,
        )
        gate_ballots = list(partial.gate_ballots)
        completed_reviewers = {ballot.reviewer for ballot in gate_ballots}
        remaining = [r for r in reviewers if r.slot not in completed_reviewers]
        if remaining:
            extra = self._run_gate_ballots_parallel(
                remaining,
                partial.final_idea,
                debate_summary,
                proposer_slot=partial.proposer,
                concurrency=self._settings.generation_review_concurrency,
            )
            gate_ballots.extend(extra)
        return self._finalize_session(
            proposer_slot=partial.proposer,
            reviewer_slots=partial.reviewers,
            seed_paper=seed_paper,
            initial_idea=partial.initial_idea,
            current_idea=partial.final_idea,
            rounds=partial.rounds,
            gate_ballots=gate_ballots,
            model_registry=model_registry,
        )

    def _finalize_session(
        self,
        *,
        proposer_slot: str,
        reviewer_slots: list[str],
        seed_paper: PaperRecord,
        initial_idea: ResearchIdea,
        current_idea: ResearchIdea,
        rounds: list[DebateRoundRecord],
        gate_ballots: list[GateBallot],
        model_registry: dict[str, str],
    ) -> IdeaSessionResult:
        vote_threshold = gate_vote_threshold(len(gate_ballots))
        novelty_ok, feasibility_ok = passes_gate_votes(gate_ballots, threshold=vote_threshold)
        passed_gate = novelty_ok and feasibility_ok
        aggregate = aggregate_importance(rounds[-1].reviewer_reports if rounds else [])

        rejected_reason = None
        if not passed_gate:
            parts = []
            if not novelty_ok:
                parts.append(f"novelty gate < {vote_threshold}/{len(gate_ballots)}")
            if not feasibility_ok:
                parts.append(f"feasibility gate < {vote_threshold}/{len(gate_ballots)}")
            rejected_reason = "; ".join(parts)

        result = IdeaSessionResult(
            proposer=proposer_slot,
            reviewers=reviewer_slots,
            seed_paper_id=seed_paper.paper_id,
            initial_idea=initial_idea,
            final_idea=current_idea,
            rounds=rounds,
            gate_ballots=gate_ballots,
            passed_gate=passed_gate,
            aggregate_importance=aggregate,
            rejected_reason=rejected_reason,
        )
        self._audit(
            "session_completed",
            {
                **result.model_dump(),
                "proposer_model": model_registry[proposer_slot],
            },
        )
        return result


    def _gather_round_evidence(
        self,
        *,
        seed_text: str,
        seed_title: str,
        current_idea: ResearchIdea,
        reference_context: ReferenceContext | None = None,
    ) -> tuple[list, list, list, list]:
        """Fetch novelty / feasibility / importance evidence in parallel."""
        from concurrent.futures import ThreadPoolExecutor

        idea_text = current_idea.model_dump_json()

        def _novelty():
            self._check_cancelled()
            raw = self._search.find_similar_work(seed_text=seed_text, idea_text=idea_text)
            if reference_context is not None:
                return merge_with_search_results(reference_context, raw)
            return raw

        def _feasibility():
            self._check_cancelled()
            return self._search.find_feasibility_evidence(
                current_idea.key_dependencies,
                current_idea.summary,
            )

        def _importance():
            self._check_cancelled()
            return self._search.find_importance_evidence(
                f"{seed_title} {current_idea.problem_gap}"
            )

        with ThreadPoolExecutor(max_workers=3) as executor:
            fut_n = executor.submit(_novelty)
            fut_f = executor.submit(_feasibility)
            fut_i = executor.submit(_importance)
            novelty_evidence = fut_n.result()
            feasibility_evidence = fut_f.result()
            importance_evidence = fut_i.result()
        combined = self._dedupe_evidence(
            novelty_evidence + feasibility_evidence + importance_evidence
        )
        return novelty_evidence, feasibility_evidence, importance_evidence, combined

    @staticmethod
    def _dedupe_evidence(records: list[PaperRecord]) -> list[PaperRecord]:
        return dedupe_paper_records(records)
