"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from dotenv import load_dotenv

from ai_professor.config import DEFAULT_MODEL_IDS, get_settings
from ai_professor.jobs.run_layout import run_dir as layout_run_dir
from ai_professor.models.enums import EvaluationMode, InputMode, ReconstructionMode
from ai_professor.models.participants import MIN_PARTICIPANTS, min_participants_for_input_mode
from ai_professor.pipeline.orchestrator import PipelineOrchestrator
from ai_professor.search.seed_precheck import (
    is_precheck_launch_ready,
    precheck_seed_paper,
    summarize_precheck_results,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-professor",
        description="Multi-model adversarial research ideation with search-grounded verification.",
    )
    parser.add_argument(
        "--input-mode",
        choices=[InputMode.GENERATION.value, InputMode.RECONSTRUCTION.value],
        default=InputMode.GENERATION.value,
        help="Generation (default) or reconstruction benchmark mode.",
    )
    parser.add_argument(
        "--reconstruction-mode",
        choices=[ReconstructionMode.DEFAULT.value, ReconstructionMode.MULTI_AGENT.value],
        default=ReconstructionMode.DEFAULT.value,
        help=(
            "When --input-mode=reconstruction: default (per-model Step A) or "
            "multi_agent (per-slot review + Swiss tournament)."
        ),
    )
    parser.add_argument(
        "--seed-paper",
        help="Single seed paper: uploaded file ref, preprint ID, URL, DOI, or title",
    )
    parser.add_argument(
        "--seed-papers",
        nargs="+",
        help="One or more seed papers (reconstruction benchmark supports batch evaluation).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help=f"OpenRouter model IDs to participate (minimum {MIN_PARTICIPANTS})",
    )
    parser.add_argument(
        "--judge-model",
        action="append",
        dest="judge_models",
        help="Judge model for reconstruction benchmark (repeatable; defaults to RECONSTRUCTION_JUDGE_MODEL).",
    )
    parser.add_argument(
        "--evaluation-mode",
        choices=[mode.value for mode in EvaluationMode],
        default=EvaluationMode.DEFAULT.value,
        help=(
            "Evaluation mode for generation: default (LLM judges + tournament), "
            "hindsight (time-split future impact), or x (same as default, plus a faithful 3-post X thread)."
        ),
    )
    parser.add_argument(
        "--cutoff-date",
        help="Temporal cutoff T for HindSight mode (YYYY-MM-DD). Required when --evaluation-mode=hindsight.",
    )
    parser.add_argument(
        "--precheck-seeds",
        action="store_true",
        help="Validate seed papers (DOI, online refs, Step A refs) and exit without launching.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def _print_benchmark_summary(results: list) -> None:
    summary = None
    for item in results:
        if item.benchmark_summary is not None:
            summary = item.benchmark_summary
            break
    if summary is None:
        return
    print("\n=== Reconstruction Benchmark ===")
    print(f"Papers: {summary.total_papers} · Cases: {summary.total_cases}")
    print(f"Judges: {', '.join(summary.judge_model_ids)}")
    print("\nPer-model match rates:")
    for row in summary.per_model:
        print(
            f"  {row.proposer} ({row.proposer_model_id}): "
            f"Match rate={row.match_rate:.1%} ({row.paper_count} papers)"
        )


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        settings = get_settings()
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        print("Create .env in the project root and set OPENROUTER_API_KEY.", file=sys.stderr)
        return 1

    seed_papers = list(args.seed_papers or [])
    if args.seed_paper:
        seed_papers.insert(0, args.seed_paper)
    seed_papers = [paper.strip() for paper in seed_papers if paper and paper.strip()]
    if not seed_papers:
        print("Error: provide --seed-paper or --seed-papers.", file=sys.stderr)
        return 1

    input_mode = InputMode(args.input_mode)
    reconstruction_mode = ReconstructionMode(args.reconstruction_mode)
    if input_mode != InputMode.RECONSTRUCTION:
        reconstruction_mode = ReconstructionMode.DEFAULT
    evaluation_mode = EvaluationMode(args.evaluation_mode)
    if input_mode == InputMode.RECONSTRUCTION and evaluation_mode != EvaluationMode.DEFAULT:
        print("Error: reconstruction benchmark only supports default evaluation mode.", file=sys.stderr)
        return 1
    if evaluation_mode == EvaluationMode.HINDSIGHT and not args.cutoff_date:
        print("Error: --cutoff-date is required for HindSight mode.", file=sys.stderr)
        return 1
    if args.models is not None:
        required = min_participants_for_input_mode(
            input_mode,
            reconstruction_mode=reconstruction_mode,
        )
        if len(args.models) < required:
            print(
                f"Error: need at least {required} model(s) for "
                f"{input_mode.value}/{reconstruction_mode.value}.",
                file=sys.stderr,
            )
            return 1

    judge_model_ids = args.judge_models or [settings.reconstruction_judge_model]

    print("AI Professor run configuration:")
    print(f"  Input mode: {input_mode.value}")
    if input_mode == InputMode.RECONSTRUCTION:
        print(f"  Reconstruction mode: {reconstruction_mode.value}")
    print(f"  Seed papers: {len(seed_papers)}")
    for index, seed in enumerate(seed_papers, start=1):
        print(f"    {index}. {seed}")
    print(f"  Evaluation mode: {evaluation_mode.value}")
    if input_mode == InputMode.RECONSTRUCTION:
        print(f"  Judge model(s): {', '.join(judge_model_ids)}")
    if args.cutoff_date:
        print(f"  Cutoff date: {args.cutoff_date}")
    for slot, model_id in settings.model_registry.items():
        default = DEFAULT_MODEL_IDS.get(slot, "")
        marker = "" if model_id == default else " (override)"
        print(f"  {slot}: {model_id}{marker}")
    print(f"  Max debate rounds: {settings.max_debate_rounds}")
    print(f"  Log directory: {settings.log_output_dir}")

    if args.precheck_seeds:
        print("\n=== Seed Precheck ===")
        results = [
            precheck_seed_paper(seed, settings=settings, index=index)
            for index, seed in enumerate(seed_papers)
        ]
        for item in results:
            label = item.get("title") or item.get("seed_ref")
            status = "READY" if item.get("ready") else "FAIL"
            doi = item.get("doi") or "—"
            print(
                f"[{status}] {label}\n"
                f"  DOI: {doi}\n"
                f"  Online refs: {item.get('online_ref_count', 0)}"
                f" · Step A visible: {item.get('step_a_visible_count', 0)}"
                f" · cutoff: {item.get('step_a_cutoff') or '—'}"
            )
            for issue in item.get("issues") or []:
                print(f"  - {issue}")
            if item.get("suggestion"):
                print(f"  → {item['suggestion']}")
        print()
        print(summarize_precheck_results(results))
        ready_count = sum(1 for item in results if item.get("ready"))
        return 0 if is_precheck_launch_ready(ready_count, len(results)) else 1

    orchestrator = PipelineOrchestrator(settings)
    seed_input: str | list[str] = seed_papers if len(seed_papers) > 1 else seed_papers[0]
    try:
        outcome = orchestrator.run(
            seed_input,
            model_ids=args.models,
            evaluation_mode=evaluation_mode,
            cutoff_date=args.cutoff_date,
            input_mode=input_mode,
            reconstruction_mode=reconstruction_mode,
            judge_model_ids=judge_model_ids,
        )
    except Exception as exc:
        logging.exception("Pipeline failed")
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    results = outcome if isinstance(outcome, list) else [outcome]
    primary = results[0]

    print("\n=== Run Complete ===")
    print(f"Run ID: {primary.run_id}")
    if primary.duration_seconds is not None:
        print(f"Duration: {primary.duration_seconds:.1f}s")

    if input_mode == InputMode.RECONSTRUCTION:
        _print_benchmark_summary(results)
        print(f"Artifacts: {layout_run_dir(settings.log_output_dir, primary.run_id)}")
        print(json.dumps([item.model_dump(mode="json") for item in results], indent=2))
        return 0

    print(f"Seed: {primary.seed_paper_title} ({primary.seed_paper_id})")
    print(f"Candidate pool size: {len(primary.candidate_pool)}")
    if primary.winner_session_id:
        winner = next(
            session
            for session in primary.sessions
            if session.session_id == primary.winner_session_id
        )
        print(f"Winner proposer: {winner.proposer}")
        print(f"Winner title: {winner.final_idea.title}")
        if winner.hindsight is not None:
            print(f"HindSight score: {winner.hindsight.score:.3f}")
        if primary.x_thread and primary.x_thread.posts:
            print("\n=== X Thread (3 posts) ===")
            for post in primary.x_thread.posts:
                print(f"[{post.index}/{len(primary.x_thread.posts)} · {post.role} · {len(post.text)} chars]")
                print(post.text)
                print()
    else:
        print("No winner selected (empty candidate pool).")

    print(f"Artifacts: {layout_run_dir(settings.log_output_dir, primary.run_id)}")
    print(json.dumps(primary.model_dump(mode="json"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
