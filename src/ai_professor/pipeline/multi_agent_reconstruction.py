"""Multi-agent reconstruction: refs-only cross-model review + Swiss (fair vs Default)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from ai_professor.agents.idea_reconstructor import IdeaReconstructor
from ai_professor.agents.proposer import ProposerAgent
from ai_professor.agents.reviewer import ReviewerAgent, aggregate_importance
from ai_professor.config import Settings
from ai_professor.evaluation.reconstruction import select_proxy_hypothesis
from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.enums import ReconstructionMode
from ai_professor.models.schemas import (
    DebateRoundRecord,
    IdeaSessionResult,
    PlausibleIdea,
    ReconstructionBenchmarkCase,
    ReconstructionResult,
    ReferenceContext,
    ResearchIdea,
    TournamentMatchResult,
)
from ai_professor.pipeline.reference_pipeline import (
    judge_reconstruction_with_judges,
    run_step_a,
)
from ai_professor.pipeline.tournament import SwissTournament
from ai_professor.search.agent import SearchAgent
from ai_professor.search.references import anonymous_reference_block

MULTI_AGENT_PROPOSER_SLOT = "multi-agent"
MULTI_AGENT_PROPOSER_MODEL_ID = "multi-agent"
HYPOTHESIS_SLOT_COUNT = IdeaReconstructor.HYPOTHESIS_COUNT


def _check_cancelled(should_cancel: Callable[[], bool] | None) -> None:
    if should_cancel and should_cancel():
        raise RunCancelledError("Run cancelled by user")


def _as_plausible(
    idea: ResearchIdea,
    *,
    origin: PlausibleIdea | None = None,
    proposer_slot: str,
    proposer_model_id: str,
) -> PlausibleIdea:
    support_refs = list(origin.support_refs) if origin is not None else []
    plausibility = origin.plausibility if origin is not None else "medium"
    unsupported = list(origin.unsupported_claims) if origin is not None else []
    if isinstance(idea, PlausibleIdea):
        support_refs = list(idea.support_refs) or support_refs
        plausibility = idea.plausibility or plausibility
        unsupported = list(idea.unsupported_claims) or unsupported
    return PlausibleIdea(
        title=idea.title,
        summary=idea.summary,
        problem_gap=idea.problem_gap,
        proposed_approach=idea.proposed_approach,
        key_dependencies=list(idea.key_dependencies),
        expected_contribution=idea.expected_contribution,
        revision=idea.revision,
        support_refs=support_refs,
        plausibility=plausibility,
        unsupported_claims=unsupported,
        origin_proposer=proposer_slot,
        origin_proposer_model_id=proposer_model_id,
    )


def _fallback_winner(sessions: list[IdeaSessionResult]) -> IdeaSessionResult:
    if not sessions:
        raise ValueError("No multi-agent slot candidates available")
    ranked = sorted(
        sessions,
        key=lambda session: (
            {"high": 0, "medium": 1, "low": 2}.get(session.aggregate_importance.value, 3),
            session.proposer,
        ),
    )
    return ranked[0]


def run_refs_only_slot_session(
    *,
    proposer_slot: str,
    reviewer_slots: list[str],
    model_registry: dict[str, str],
    hypothesis: PlausibleIdea,
    reference_block: str,
    llm: OpenRouterClient,
    settings: Settings,
    audit: Callable[[str, dict], None],
    should_cancel: Callable[[], bool] | None = None,
    review_concurrency: int = 1,
) -> IdeaSessionResult:
    """Review + optional revise using ONLY the blind reference corpus (no web search/gate)."""
    _check_cancelled(should_cancel)
    if not reviewer_slots:
        raise ValueError("At least one reviewer is required")

    proposer = ProposerAgent(
        llm,
        model_registry[proposer_slot],
        search=None,
        slot=proposer_slot,
    )
    reviewers = [
        ReviewerAgent(llm, model_registry[slot], slot) for slot in reviewer_slots
    ]
    initial_idea: ResearchIdea = hypothesis
    current_idea: ResearchIdea = hypothesis
    rounds: list[DebateRoundRecord] = []

    audit(
        "idea_generated",
        {
            "proposer": proposer_slot,
            "proposer_model": model_registry[proposer_slot],
            "idea": hypothesis.model_dump(),
            "input_mode": "multi_agent_reconstruction",
            "pre_generated": True,
            "refs_only": True,
        },
    )

    # One reconstruction review+revise round is enough for fairness/cost; reuse
    # max_debate_rounds only as an upper bound (capped for reconstruction).
    max_rounds = min(2, max(1, settings.max_debate_rounds))
    for round_index in range(1, max_rounds + 1):
        _check_cancelled(should_cancel)

        def _review_one(reviewer: ReviewerAgent):
            _check_cancelled(should_cancel)
            return reviewer.review_reconstruction_fit(current_idea, reference_block)

        workers = min(max(1, review_concurrency), len(reviewers))
        if workers <= 1:
            reviewer_reports = [_review_one(reviewer) for reviewer in reviewers]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                reviewer_reports = list(executor.map(_review_one, reviewers))

        for index, (reviewer, report) in enumerate(
            zip(reviewers, reviewer_reports, strict=True),
            start=1,
        ):
            audit(
                "reviewer_report",
                {
                    "round": round_index,
                    "proposer": proposer_slot,
                    "reviewer": reviewer.slot,
                    "completed_count": index,
                    "total_reviewers": len(reviewers),
                    "report": report.model_dump(),
                    "refs_only": True,
                },
            )
        audit(
            "review_round",
            {
                "round": round_index,
                "proposer": proposer_slot,
                "reviewers": list(reviewer_slots),
                "report_count": len(reviewer_reports),
                "refs_only": True,
            },
        )

        defense = None
        if round_index < max_rounds:
            _check_cancelled(should_cancel)
            defense = proposer.revise_reconstruction_hypothesis(
                current_idea,
                json.dumps([report.model_dump() for report in reviewer_reports], indent=2),
                reference_block,
            )
            if defense.revised_idea is not None:
                current_idea = _as_plausible(
                    defense.revised_idea,
                    origin=hypothesis if isinstance(hypothesis, PlausibleIdea) else None,
                    proposer_slot=proposer_slot,
                    proposer_model_id=model_registry[proposer_slot],
                )
            audit(
                "defense_round",
                {
                    "round": round_index,
                    "proposer": proposer_slot,
                    "defense": defense.model_dump(),
                    "refs_only": True,
                },
            )

        rounds.append(
            DebateRoundRecord(
                round_index=round_index,
                idea_snapshot=current_idea,
                search_evidence=[],
                reviewer_reports=reviewer_reports,
                defense=defense,
                early_stop=defense is None,
            )
        )

    # No Generation novelty/feasibility gate: all candidates enter Swiss.
    result = IdeaSessionResult(
        proposer=proposer_slot,
        reviewers=reviewer_slots,
        seed_paper_id=f"recon-hyp-{proposer_slot}",
        initial_idea=initial_idea,
        final_idea=current_idea,
        rounds=rounds,
        gate_ballots=[],
        passed_gate=True,
        aggregate_importance=aggregate_importance(
            rounds[-1].reviewer_reports if rounds else []
        ),
        rejected_reason=None,
    )
    audit(
        "session_completed",
        {
            **result.model_dump(),
            "proposer_model": model_registry[proposer_slot],
            "refs_only": True,
        },
    )
    return result


def run_slot_tournament(
    *,
    slot_index: int,
    per_model_reconstructions: dict[str, ReconstructionResult],
    model_registry: dict[str, str],
    proposer_order: list[str],
    reference_context: ReferenceContext,
    llm: OpenRouterClient,
    tournament: SwissTournament,
    settings: Settings,
    audit: Callable[[str, dict], None],
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[PlausibleIdea, list[IdeaSessionResult], list[TournamentMatchResult]]:
    """Refs-only review + Swiss for hypothesis slot ``slot_index`` (0-based)."""
    _check_cancelled(should_cancel)
    reference_block = anonymous_reference_block(reference_context)
    candidates_raw: list[tuple[str, PlausibleIdea]] = []
    for proposer_slot in proposer_order:
        reconstruction = per_model_reconstructions.get(proposer_slot)
        if reconstruction is None or slot_index >= len(reconstruction.hypotheses):
            continue
        hyp = reconstruction.hypotheses[slot_index].model_copy(
            update={
                "origin_proposer": proposer_slot,
                "origin_proposer_model_id": model_registry[proposer_slot],
            }
        )
        candidates_raw.append((proposer_slot, hyp))

    if not candidates_raw:
        raise ValueError(f"No hypotheses available for slot {slot_index + 1}")

    audit(
        "multi_agent_slot_started",
        {
            "slot_index": slot_index + 1,
            "candidate_count": len(candidates_raw),
            "proposers": [slot for slot, _ in candidates_raw],
            "refs_only": True,
        },
    )

    review_concurrency = settings.multi_agent_review_concurrency

    def _review_one(item: tuple[str, PlausibleIdea]) -> IdeaSessionResult:
        proposer_slot, hypothesis = item
        reviewer_slots = [slot for slot in model_registry if slot != proposer_slot]
        return run_refs_only_slot_session(
            proposer_slot=proposer_slot,
            reviewer_slots=reviewer_slots,
            model_registry=model_registry,
            hypothesis=hypothesis,
            reference_block=reference_block,
            llm=llm,
            settings=settings,
            audit=audit,
            should_cancel=should_cancel,
            review_concurrency=max(1, review_concurrency // max(1, len(candidates_raw))),
        )

    workers = min(max(1, review_concurrency), len(candidates_raw))
    if workers <= 1:
        sessions = [_review_one(item) for item in candidates_raw]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            sessions = list(executor.map(_review_one, candidates_raw))

    # All sessions pass gate by construction; Swiss among all n candidates.
    winner_session_id, matches = tournament.run(
        sessions,
        model_registry=model_registry,
        match_concurrency=settings.multi_agent_swiss_match_concurrency,
        ballot_concurrency=settings.multi_agent_swiss_ballot_concurrency,
    )
    winner: IdeaSessionResult | None = None
    if winner_session_id:
        winner = next(
            (session for session in sessions if session.session_id == winner_session_id),
            None,
        )
    if winner is None:
        winner = _fallback_winner(sessions)

    origin = next(
        (hyp for slot, hyp in candidates_raw if slot == winner.proposer),
        None,
    )
    champion = _as_plausible(
        winner.final_idea,
        origin=origin,
        proposer_slot=winner.proposer,
        proposer_model_id=model_registry[winner.proposer],
    )
    audit(
        "multi_agent_slot_completed",
        {
            "slot_index": slot_index + 1,
            "winner_proposer": winner.proposer,
            "winner_model_id": model_registry[winner.proposer],
            "candidate_count": len(sessions),
            "champion": champion.model_dump(mode="json"),
            "match_count": len(matches),
            "refs_only": True,
        },
    )
    return champion, sessions, matches


def build_multi_agent_reconstruction(
    per_model_reconstructions: dict[str, ReconstructionResult],
    *,
    model_registry: dict[str, str],
    proposer_order: list[str],
    reference_context: ReferenceContext,
    llm: OpenRouterClient,
    search: SearchAgent | None = None,
    settings: Settings,
    audit: Callable[[str, dict], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[ReconstructionResult, list[IdeaSessionResult], list[TournamentMatchResult]]:
    del search  # Fairness: Multi-agent reconstruction never uses external search.
    audit = audit or (lambda _event, _payload: None)
    reference_block = anonymous_reference_block(reference_context)
    tournament = SwissTournament(
        llm,
        search=None,
        audit=audit,
        should_cancel=should_cancel,
        reconstruction_mode=True,
        reference_block=reference_block,
    )

    slot_count = HYPOTHESIS_SLOT_COUNT
    for reconstruction in per_model_reconstructions.values():
        if reconstruction.hypotheses:
            slot_count = min(slot_count, len(reconstruction.hypotheses))
    if slot_count < 1:
        return (
            ReconstructionResult(
                selection_rationale="Multi-agent reconstruction had no usable hypotheses.",
            ),
            [],
            [],
        )

    def _slot(slot_index: int):
        return run_slot_tournament(
            slot_index=slot_index,
            per_model_reconstructions=per_model_reconstructions,
            model_registry=model_registry,
            proposer_order=proposer_order,
            reference_context=reference_context,
            llm=llm,
            tournament=tournament,
            settings=settings,
            audit=audit,
            should_cancel=should_cancel,
        )

    workers = min(max(1, settings.multi_agent_slot_concurrency), slot_count)
    if workers <= 1:
        slot_results = [_slot(index) for index in range(slot_count)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            slot_results = list(executor.map(_slot, range(slot_count)))

    champions = [item[0] for item in slot_results]
    all_sessions = [session for item in slot_results for session in item[1]]
    all_matches = [match for item in slot_results for match in item[2]]
    reconstruction = ReconstructionResult(
        hypotheses=champions,
        selection_rationale=(
            "Multi-agent reconstruction (refs-only): each hypothesis is the Swiss "
            "winner among models' aligned slot candidates after cross-model review "
            "grounded solely in the blind reference corpus (no external search / "
            "no novelty gate)."
        ),
    )
    reconstruction = reconstruction.model_copy(
        update={"selected_proxy": select_proxy_hypothesis(reconstruction)},
    )
    audit(
        "multi_agent_hypotheses_assembled",
        {
            "hypothesis_count": len(champions),
            "hypotheses": [item.model_dump(mode="json") for item in champions],
            "selected_proxy": (
                reconstruction.selected_proxy.model_dump(mode="json")
                if reconstruction.selected_proxy is not None
                else None
            ),
            "origins": [
                {
                    "slot_index": index + 1,
                    "proposer": hyp.origin_proposer,
                    "proposer_model_id": hyp.origin_proposer_model_id,
                }
                for index, hyp in enumerate(champions)
            ],
            "refs_only": True,
        },
    )
    return reconstruction, all_sessions, all_matches


def generate_per_model_step_a(
    reference_context: ReferenceContext,
    *,
    llm: OpenRouterClient,
    model_registry: dict[str, str],
    proposer_order: list[str],
    settings: Settings,
    audit: Callable[[str, dict], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, ReconstructionResult]:
    audit = audit or (lambda _event, _payload: None)

    def _one(proposer_slot: str) -> tuple[str, ReconstructionResult]:
        _check_cancelled(should_cancel)
        reconstruction = run_step_a(
            reference_context,
            llm=llm,
            model_id=model_registry[proposer_slot],
            proposer_slot=proposer_slot,
            audit=audit,
        )
        return proposer_slot, reconstruction

    workers = min(max(1, settings.multi_agent_step_a_concurrency), len(proposer_order))
    if workers <= 1:
        pairs = [_one(slot) for slot in proposer_order]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pairs = list(executor.map(_one, proposer_order))
    return {slot: reconstruction for slot, reconstruction in pairs}


def run_multi_agent_reconstruction_case(
    reference_context: ReferenceContext,
    *,
    seed_title: str,
    seed_abstract: str,
    llm: OpenRouterClient,
    search: SearchAgent | None = None,
    settings: Settings,
    model_registry: dict[str, str],
    proposer_order: list[str],
    judge_model_ids: list[str],
    audit: Callable[[str, dict], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[ReconstructionBenchmarkCase, list[IdeaSessionResult], list[TournamentMatchResult]]:
    audit = audit or (lambda _event, _payload: None)
    per_model = generate_per_model_step_a(
        reference_context,
        llm=llm,
        model_registry=model_registry,
        proposer_order=proposer_order,
        settings=settings,
        audit=audit,
        should_cancel=should_cancel,
    )
    reconstruction, sessions, matches = build_multi_agent_reconstruction(
        per_model,
        model_registry=model_registry,
        proposer_order=proposer_order,
        reference_context=reference_context,
        llm=llm,
        search=search,
        settings=settings,
        audit=audit,
        should_cancel=should_cancel,
    )
    origin_ids = [
        hyp.origin_proposer_model_id or ""
        for hyp in reconstruction.hypotheses
    ]
    case = judge_reconstruction_with_judges(
        seed_title,
        seed_abstract,
        reconstruction,
        llm=llm,
        judge_model_ids=judge_model_ids,
        proposer_slot=MULTI_AGENT_PROPOSER_SLOT,
        proposer_model_id=MULTI_AGENT_PROPOSER_MODEL_ID,
        judge_concurrency=settings.reconstruction_judge_concurrency,
        audit=audit,
        hypothesis_origin_model_ids=origin_ids,
        reconstruction_mode=ReconstructionMode.MULTI_AGENT,
    )
    return case, sessions, matches
