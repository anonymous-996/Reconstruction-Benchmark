"""Swiss-system tournament for candidate ideas."""

from __future__ import annotations

import random
from typing import Callable

from ai_professor.agents.prompts import TOURNAMENT_HINDSIGHT_SYSTEM, TOURNAMENT_SYSTEM, RECONSTRUCTION_TOURNAMENT_SYSTEM
from ai_professor.evaluation.hindsight import format_hindsight_assessment
from ai_professor.jobs.exceptions import RunCancelledError
from ai_professor.llm.openrouter import OpenRouterClient
from ai_professor.models.enums import ImportanceLevel
from ai_professor.models.schemas import (
    IdeaSessionResult,
    PaperRecord,
    TournamentBallot,
    TournamentMatchResult,
)
from ai_professor.search.agent import SearchAgent

_TOURNAMENT_JSON_ATTEMPTS = 3

_IMPORTANCE_WEIGHTS = {
    ImportanceLevel.HIGH: 3,
    ImportanceLevel.MEDIUM: 2,
    ImportanceLevel.LOW: 1,
}


def importance_weight(level: ImportanceLevel) -> int:
    return _IMPORTANCE_WEIGHTS[level]


def tiebreak_by_importance(
    candidate_a: IdeaSessionResult,
    candidate_b: IdeaSessionResult,
) -> IdeaSessionResult:
    weight_a = importance_weight(candidate_a.aggregate_importance)
    weight_b = importance_weight(candidate_b.aggregate_importance)
    if weight_a > weight_b:
        return candidate_a
    if weight_b > weight_a:
        return candidate_b
    return candidate_a


def _rank_key(
    candidate: IdeaSessionResult,
    scores: dict[str, float],
    *,
    use_hindsight: bool = False,
) -> tuple[float, float, int, str]:
    hindsight_score = (
        candidate.hindsight.score
        if use_hindsight and candidate.hindsight is not None
        else None
    )
    return (
        -scores[candidate.session_id],
        -hindsight_score if hindsight_score is not None else 0.0,
        -importance_weight(candidate.aggregate_importance),
        candidate.session_id,
    )


def swiss_round_count(candidate_count: int) -> int:
    if candidate_count <= 1:
        return 0
    return max(1, candidate_count - 1)


def swiss_pairings(
    candidates: list[IdeaSessionResult],
    scores: dict[str, float],
    played_pairs: set[frozenset[str]],
    *,
    round_index: int,
    use_hindsight: bool = False,
) -> list[tuple[IdeaSessionResult, IdeaSessionResult | None]]:
    if len(candidates) <= 1:
        return []

    if round_index == 0:
        ordered = candidates[:]
        random.shuffle(ordered)
        return _pair_consecutive(ordered)

    ranked = sorted(
        candidates,
        key=lambda candidate: _rank_key(candidate, scores, use_hindsight=use_hindsight),
    )
    return _pair_similar_scores(ranked, played_pairs)


def _pair_consecutive(
    ordered: list[IdeaSessionResult],
) -> list[tuple[IdeaSessionResult, IdeaSessionResult | None]]:
    pairs: list[tuple[IdeaSessionResult, IdeaSessionResult | None]] = []
    index = 0
    while index < len(ordered):
        if index + 1 >= len(ordered):
            pairs.append((ordered[index], None))
            break
        pairs.append((ordered[index], ordered[index + 1]))
        index += 2
    return pairs


def _pair_similar_scores(
    ranked: list[IdeaSessionResult],
    played_pairs: set[frozenset[str]],
) -> list[tuple[IdeaSessionResult, IdeaSessionResult | None]]:
    pairs = _pair_consecutive(ranked)
    if not played_pairs:
        return pairs

    for index, (candidate_a, candidate_b) in enumerate(pairs):
        if candidate_b is None:
            continue
        pair_key = frozenset({candidate_a.session_id, candidate_b.session_id})
        if pair_key not in played_pairs:
            continue
        for swap_index in range(index + 1, len(pairs)):
            swap_a, swap_b = pairs[swap_index]
            if swap_b is None:
                continue
            swap_key = frozenset({swap_a.session_id, swap_b.session_id})
            if swap_key in played_pairs:
                continue
            pairs[index] = (candidate_a, swap_b)
            pairs[swap_index] = (swap_a, candidate_b)
            break
    return pairs


def match_judges(
    candidate_a: IdeaSessionResult,
    candidate_b: IdeaSessionResult,
    model_registry: dict[str, str],
) -> list[str]:
    recused = {candidate_a.proposer, candidate_b.proposer}
    eligible = sorted(slot for slot in model_registry if slot not in recused)
    if len(eligible) < 2:
        raise ValueError(
            "Expected at least two judges for a head-to-head match, "
            f"but found {len(eligible)} after recusing {sorted(recused)}"
        )
    return eligible


def judge_has_position_bias(ballots: list[TournamentBallot]) -> bool:
    """True when A/B and B/A ballots disagree (verdict flips with presentation order)."""
    ab = next((ballot for ballot in ballots if ballot.presentation_order == "A/B"), None)
    ba = next((ballot for ballot in ballots if ballot.presentation_order == "B/A"), None)
    if ab is None or ba is None:
        return False
    return ab.winner_session_id != ba.winner_session_id


def judge_position_bias_by_judge(match: TournamentMatchResult) -> dict[str, bool]:
    """Map each judge to whether their A/B and B/A ballots disagree in a match."""
    by_judge: dict[str, dict[str, TournamentBallot | None]] = {}
    for ballot in match.ballots:
        judge = ballot.judge or "?"
        if judge not in by_judge:
            by_judge[judge] = {"ab": None, "ba": None}
        order = ballot.presentation_order or "A/B"
        if order == "A/B":
            by_judge[judge]["ab"] = ballot
        else:
            by_judge[judge]["ba"] = ballot

    biased: dict[str, bool] = {}
    for judge, pair in by_judge.items():
        ab = pair["ab"]
        ba = pair["ba"]
        if ab is None or ba is None:
            continue
        biased[judge] = (
            ab.position_bias
            or ba.position_bias
            or ab.winner_session_id != ba.winner_session_id
        )
    return biased


def has_judge_position_bias_in_matches(matches: list[TournamentMatchResult]) -> bool:
    """True when any judge showed position bias in any match."""
    return any(
        any(judge_position_bias_by_judge(match).values())
        for match in matches
    )


def annotate_ballot_position_bias(
    ballots: list[TournamentBallot],
) -> list[TournamentBallot]:
    """Flag ballots when a judge's A/B and B/A verdicts disagree."""
    by_judge: dict[str, list[TournamentBallot]] = {}
    for ballot in ballots:
        by_judge.setdefault(ballot.judge, []).append(ballot)

    biased_judges = {
        judge for judge, judge_ballots in by_judge.items() if judge_has_position_bias(judge_ballots)
    }
    return [
        ballot.model_copy(update={"position_bias": ballot.judge in biased_judges})
        for ballot in ballots
    ]


def compute_match_points(
    candidate_a: IdeaSessionResult,
    candidate_b: IdeaSessionResult,
    ballots: list[TournamentBallot],
) -> tuple[dict[str, float], str | None, bool]:
    """Tally ballots and award vote_count / 2 points to each side."""
    votes: dict[str, int] = {
        candidate_a.session_id: 0,
        candidate_b.session_id: 0,
    }
    for ballot in ballots:
        votes[ballot.winner_session_id] += 1
    points = {session_id: vote_count / 2.0 for session_id, vote_count in votes.items()}
    if votes[candidate_a.session_id] > votes[candidate_b.session_id]:
        return points, candidate_a.session_id, False
    if votes[candidate_b.session_id] > votes[candidate_a.session_id]:
        return points, candidate_b.session_id, False
    return points, None, True


def biased_judge_match_points(
    candidate_a: IdeaSessionResult,
    candidate_b: IdeaSessionResult,
    ballots: list[TournamentBallot],
) -> dict[str, float]:
    """Points contributed only by judges flagged with position bias."""
    biased = [ballot for ballot in ballots if ballot.position_bias]
    if not biased:
        return {candidate_a.session_id: 0.0, candidate_b.session_id: 0.0}
    points, _, _ = compute_match_points(candidate_a, candidate_b, biased)
    return points


def compute_debiased_match_points(
    candidate_a: IdeaSessionResult,
    candidate_b: IdeaSessionResult,
    ballots: list[TournamentBallot],
    match_points: dict[str, float],
) -> dict[str, float]:
    """Subtract position-biased judges' contributions from the raw match score."""
    biased_points = biased_judge_match_points(candidate_a, candidate_b, ballots)
    return {
        session_id: max(0.0, match_points.get(session_id, 0.0) - biased_points.get(session_id, 0.0))
        for session_id in match_points
    }


class SwissTournament:
    def __init__(
        self,
        llm: OpenRouterClient,
        search: SearchAgent | None = None,
        audit: Callable[[str, dict], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        *,
        reconstruction_mode: bool = False,
        reference_block: str | None = None,
    ) -> None:
        self._llm = llm
        self._search = search
        self._audit = audit or (lambda _event, _payload: None)
        self._should_cancel = should_cancel
        self._reconstruction_mode = reconstruction_mode
        self._reference_block = reference_block or ""

    def _check_cancelled(self) -> None:
        if self._should_cancel and self._should_cancel():
            raise RunCancelledError("Run cancelled by user")

    def run(
        self,
        candidates: list[IdeaSessionResult],
        *,
        model_registry: dict[str, str],
        use_hindsight: bool = False,
        match_concurrency: int = 1,
        ballot_concurrency: int = 1,
    ) -> tuple[str | None, list[TournamentMatchResult]]:
        if self._reconstruction_mode and use_hindsight:
            raise ValueError("Reconstruction Swiss mode cannot use HindSight")
        if not candidates:
            return None, []
        if len(candidates) == 1:
            return candidates[0].session_id, []

        scores = {candidate.session_id: 0.0 for candidate in candidates}
        debias_scores = {candidate.session_id: 0.0 for candidate in candidates}
        played_pairs: set[frozenset[str]] = set()
        matches: list[TournamentMatchResult] = []
        round_count = swiss_round_count(len(candidates))

        self._audit(
            "tournament_started",
            {
                "candidate_count": len(candidates),
                "round_count": round_count,
                "use_hindsight": use_hindsight,
                "candidates": [
                    {
                        "session_id": candidate.session_id,
                        "proposer": candidate.proposer,
                        "title": candidate.final_idea.title,
                    }
                    for candidate in candidates
                ],
            },
        )

        for round_index in range(round_count):
            self._check_cancelled()
            pairings = swiss_pairings(
                candidates,
                scores,
                played_pairs,
                round_index=round_index,
                use_hindsight=use_hindsight,
            )
            active_pairings = [
                (candidate_a, candidate_b)
                for candidate_a, candidate_b in pairings
                if candidate_b is not None
            ]
            for candidate_a, candidate_b in pairings:
                if candidate_b is not None:
                    continue
                scores[candidate_a.session_id] += 1.0
                debias_scores[candidate_a.session_id] += 1.0
                self._audit(
                    "tournament_bye",
                    {
                        "round": round_index + 1,
                        "session_id": candidate_a.session_id,
                        "proposer": candidate_a.proposer,
                        "score": scores[candidate_a.session_id],
                        "debias_score": debias_scores[candidate_a.session_id],
                    },
                )

            if active_pairings:
                from concurrent.futures import ThreadPoolExecutor

                def _run_match(pair: tuple[IdeaSessionResult, IdeaSessionResult]):
                    left, right = pair
                    self._check_cancelled()
                    return self._judge_match(
                        left,
                        right,
                        model_registry=model_registry,
                        round_index=round_index + 1,
                        use_hindsight=use_hindsight,
                        ballot_concurrency=ballot_concurrency,
                    )

                workers = min(max(1, match_concurrency), len(active_pairings))
                if workers <= 1:
                    round_matches = [_run_match(pair) for pair in active_pairings]
                else:
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        round_matches = list(executor.map(_run_match, active_pairings))

                for (candidate_a, candidate_b), match in zip(
                    active_pairings,
                    round_matches,
                    strict=True,
                ):
                    matches.append(match)
                    played_pairs.add(
                        frozenset({candidate_a.session_id, candidate_b.session_id})
                    )
                    scores[candidate_a.session_id] += match.match_points.get(
                        candidate_a.session_id, 0.0
                    )
                    scores[candidate_b.session_id] += match.match_points.get(
                        candidate_b.session_id, 0.0
                    )
                    debias_scores[candidate_a.session_id] += match.debias_match_points.get(
                        candidate_a.session_id, 0.0
                    )
                    debias_scores[candidate_b.session_id] += match.debias_match_points.get(
                        candidate_b.session_id, 0.0
                    )

            self._audit(
                "tournament_round_completed",
                {
                    "round": round_index + 1,
                    "standings": [
                        {
                            "session_id": candidate.session_id,
                            "proposer": candidate.proposer,
                            "score": scores[candidate.session_id],
                            "debias_score": debias_scores[candidate.session_id],
                        }
                        for candidate in sorted(
                            candidates,
                            key=lambda item: _rank_key(
                                item, debias_scores, use_hindsight=use_hindsight
                            ),
                        )
                    ],
                },
            )

        winner_session_id = self._pick_overall_winner(
            candidates, debias_scores, use_hindsight=use_hindsight
        )
        return winner_session_id, matches

    def _judge_match(
        self,
        candidate_a: IdeaSessionResult,
        candidate_b: IdeaSessionResult,
        *,
        model_registry: dict[str, str],
        round_index: int,
        use_hindsight: bool = False,
        ballot_concurrency: int = 1,
    ) -> TournamentMatchResult:
        evidence = self._match_evidence(candidate_a, candidate_b)
        judges = match_judges(candidate_a, candidate_b, model_registry)
        recused_proposers = sorted({candidate_a.proposer, candidate_b.proposer})

        ballot_jobs: list[tuple[str, IdeaSessionResult, IdeaSessionResult, str]] = []
        for judge_slot in judges:
            ballot_jobs.append((judge_slot, candidate_a, candidate_b, "A/B"))
            ballot_jobs.append((judge_slot, candidate_b, candidate_a, "B/A"))

        def _one(
            job: tuple[str, IdeaSessionResult, IdeaSessionResult, str],
        ) -> TournamentBallot:
            judge_slot, left, right, order = job
            self._check_cancelled()
            return self._request_ballot(
                left,
                right,
                judge_slot=judge_slot,
                model_registry=model_registry,
                evidence=evidence,
                presentation_order=order,
                use_hindsight=use_hindsight,
            )

        workers = min(max(1, ballot_concurrency), len(ballot_jobs))
        if workers <= 1:
            ballots = [_one(job) for job in ballot_jobs]
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers) as executor:
                ballots = list(executor.map(_one, ballot_jobs))

        ballots = annotate_ballot_position_bias(ballots)

        match_points, winner_session_id, is_draw = compute_match_points(
            candidate_a,
            candidate_b,
            ballots,
        )
        debias_match_points = compute_debiased_match_points(
            candidate_a,
            candidate_b,
            ballots,
            match_points,
        )
        rationale = self._format_match_rationale(
            round_index=round_index,
            recused_proposers=recused_proposers,
            judges=judges,
            ballots=ballots,
            match_points=match_points,
            winner_session_id=winner_session_id,
            is_draw=is_draw,
        )
        match = TournamentMatchResult(
            candidate_a_session_id=candidate_a.session_id,
            candidate_b_session_id=candidate_b.session_id,
            winner_session_id=winner_session_id,
            is_draw=is_draw,
            rationale=rationale,
            search_evidence=evidence,
            round_index=round_index,
            recused_proposers=recused_proposers,
            ballots=ballots,
            match_points=match_points,
            debias_match_points=debias_match_points,
        )
        self._audit(
            "tournament_match",
            {
                "round": round_index,
                "recused_proposers": recused_proposers,
                "judges": judges,
                "match": match.model_dump(),
            },
        )
        return match

    def _pick_overall_winner(
        self,
        candidates: list[IdeaSessionResult],
        scores: dict[str, float],
        *,
        use_hindsight: bool = False,
    ) -> str:
        ranked = sorted(
            candidates,
            key=lambda candidate: _rank_key(
                candidate, scores, use_hindsight=use_hindsight
            ),
        )
        return ranked[0].session_id

    def _match_evidence(
        self,
        candidate_a: IdeaSessionResult,
        candidate_b: IdeaSessionResult,
    ) -> list[PaperRecord]:
        if self._reconstruction_mode:
            # Fairness: Multi-agent reconstruction Swiss uses only the blind
            # reference block, never external search evidence.
            return []
        if self._search is None:
            raise ValueError("SwissTournament requires a SearchAgent outside reconstruction mode")
        idea_a = candidate_a.final_idea
        idea_b = candidate_b.final_idea
        return self._search.find_importance_evidence(
            f"{idea_a.title} {idea_b.title} {idea_a.problem_gap} {idea_b.problem_gap}"
        )

    def _request_ballot(
        self,
        candidate_a: IdeaSessionResult,
        candidate_b: IdeaSessionResult,
        *,
        judge_slot: str,
        model_registry: dict[str, str],
        evidence: list[PaperRecord],
        presentation_order: str = "A/B",
        use_hindsight: bool = False,
    ) -> TournamentBallot:
        judge_model_id = model_registry[judge_slot]
        prompt = self._build_prompt(
            candidate_a,
            candidate_b,
            evidence,
            use_hindsight=use_hindsight,
        )
        if self._reconstruction_mode:
            system_prompt = RECONSTRUCTION_TOURNAMENT_SYSTEM
        elif use_hindsight:
            system_prompt = TOURNAMENT_HINDSIGHT_SYSTEM
        else:
            system_prompt = TOURNAMENT_SYSTEM
        stream_meta = {
            "model": judge_slot,
            "phase": "tournament",
            "label": f"Tournament match ({judge_slot}, {presentation_order})",
        }
        try:
            data = self._llm.chat_json(
                judge_model_id,
                system_prompt,
                prompt,
                stream_meta=stream_meta,
                max_attempts=_TOURNAMENT_JSON_ATTEMPTS,
            )
        except Exception as exc:
            raise ValueError(
                f"Tournament judge {judge_slot} ({presentation_order}) failed after "
                f"{_TOURNAMENT_JSON_ATTEMPTS} JSON attempts: {exc}"
            ) from exc
        return self._ballot_from_response(
            data,
            candidate_a=candidate_a,
            candidate_b=candidate_b,
            judge_slot=judge_slot,
            presentation_order=presentation_order,
        )

    @staticmethod
    def _ballot_from_response(
        data: dict,
        *,
        candidate_a: IdeaSessionResult,
        candidate_b: IdeaSessionResult,
        judge_slot: str,
        presentation_order: str,
    ) -> TournamentBallot:
        winner_label = str(data.get("winner", "")).strip().upper()
        if winner_label not in {"A", "B"}:
            raise ValueError(f"Invalid tournament winner label: {winner_label!r}")
        winner_session_id = (
            candidate_a.session_id if winner_label == "A" else candidate_b.session_id
        )
        rationale = str(data.get("rationale", "")).strip()
        if not rationale:
            rationale = f"{judge_slot} selected candidate {winner_label}."
        return TournamentBallot(
            judge=judge_slot,
            candidate_a_session_id=candidate_a.session_id,
            candidate_b_session_id=candidate_b.session_id,
            winner_session_id=winner_session_id,
            rationale=rationale,
            presentation_order=presentation_order,
        )

    def _build_prompt(
        self,
        candidate_a: IdeaSessionResult,
        candidate_b: IdeaSessionResult,
        evidence: list[PaperRecord],
        *,
        use_hindsight: bool = False,
    ) -> str:
        idea_a = candidate_a.final_idea
        idea_b = candidate_b.final_idea
        if self._reconstruction_mode:
            return f"""Anonymous reference corpus (ONLY evidence allowed):
{self._reference_block or "No resolved references."}

Candidate A (ref-fit={candidate_a.aggregate_importance.value}):
{idea_a.model_dump_json(indent=2)}

Candidate B (ref-fit={candidate_b.aggregate_importance.value}):
{idea_b.model_dump_json(indent=2)}

Choose the hypothesis that better reconstructs the latent research idea implied by the reference corpus.
Do not use external knowledge. Do not prefer novelty for its own sake."""
        if use_hindsight:
            return f"""Candidate A:
{idea_a.model_dump_json(indent=2)}

Session importance (LLM, may over-weight novelty): {candidate_a.aggregate_importance.value}
HindSight future-impact assessment:
{format_hindsight_assessment(candidate_a.hindsight)}

Candidate B:
{idea_b.model_dump_json(indent=2)}

Session importance (LLM, may over-weight novelty): {candidate_b.aggregate_importance.value}
HindSight future-impact assessment:
{format_hindsight_assessment(candidate_b.hindsight)}

Search evidence (pre-cutoff field context):
{SearchAgent.format_evidence_block(evidence)}

Choose the idea with stronger HindSight future-impact evidence and feasibility density.
Do not favor an idea mainly because it sounds more novel or has higher session importance."""
        return f"""Candidate A (importance={candidate_a.aggregate_importance.value}):
{idea_a.model_dump_json(indent=2)}

Candidate B (importance={candidate_b.aggregate_importance.value}):
{idea_b.model_dump_json(indent=2)}

Search evidence:
{SearchAgent.format_evidence_block(evidence)}

Choose the idea with stronger importance and feasibility density."""

    @staticmethod
    def _format_match_rationale(
        *,
        round_index: int,
        recused_proposers: list[str],
        judges: list[str],
        ballots: list[TournamentBallot],
        match_points: dict[str, float],
        winner_session_id: str | None,
        is_draw: bool,
    ) -> str:
        ballot_lines = " ".join(
            f"Judge {ballot.judge} ({ballot.presentation_order}): "
            f"winner={ballot.winner_session_id}; {ballot.rationale}"
            for ballot in ballots
        )
        points_line = ", ".join(
            f"{session_id}={points:g}" for session_id, points in sorted(match_points.items())
        )
        outcome = (
            f"Draw ({points_line})"
            if is_draw
            else f"Match winner: {winner_session_id} ({points_line})"
        )
        return (
            f"Round {round_index}: recused proposers {', '.join(recused_proposers)}. "
            f"{ballot_lines} "
            f"{outcome}."
        )


# Backward-compatible alias for imports/tests in transition.
BracketTournament = SwissTournament
