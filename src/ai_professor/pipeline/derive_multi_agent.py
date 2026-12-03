"""Derive a Multi-agent reconstruction run from a completed Default run.

Freezes per-paper ReferenceContext so Multi-agent uses exactly the same blind
refs as Default (no re-resolution).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ai_professor.models.enums import ReconstructionMode, is_reconstruction_mode, normalize_reconstruction_mode
from ai_professor.models.schemas import PipelineResult, ReferenceContext
from ai_professor.pipeline.benchmark_repropose import (
    hydrate_results_with_audit_references,
)
from ai_professor.search.paper_identity import seed_ref_identity_key
from ai_professor.search.references import step_a_visible_entries


class FrozenSeedPaper(BaseModel):
    seed_ref: str
    seed_paper_id: str = ""
    seed_paper_title: str = ""
    seed_paper_abstract: str = ""
    reference_context: ReferenceContext
    refs_fingerprint: str = ""


class FrozenRefsBundle(BaseModel):
    source_run_id: str
    reconstruction_mode: ReconstructionMode = ReconstructionMode.MULTI_AGENT
    papers: list[FrozenSeedPaper] = Field(default_factory=list)

    def by_seed_ref(self) -> dict[str, ReferenceContext]:
        mapping: dict[str, ReferenceContext] = {}
        for paper in self.papers:
            mapping[paper.seed_ref] = paper.reference_context
            for value in (paper.seed_paper_id, paper.seed_paper_title, paper.seed_ref):
                key = seed_ref_identity_key(value)
                if key:
                    mapping[key] = paper.reference_context
                    mapping[value] = paper.reference_context
        return mapping

    def seed_refs_in_order(self) -> list[str]:
        return [paper.seed_ref for paper in self.papers]

    def titles_in_order(self) -> list[str]:
        return [
            paper.seed_paper_title or paper.seed_ref
            for paper in self.papers
        ]


def fingerprint_reference_context(context: ReferenceContext) -> str:
    """Stable fingerprint of the Step-A-visible blind reference set."""
    payload: dict[str, Any] = {
        "step_a_cutoff": context.step_a_cutoff,
        "visible": [],
    }
    for entry in step_a_visible_entries(context):
        record = entry.resolved
        if record is None:
            continue
        payload["visible"].append(
            {
                "anonymous_id": entry.anonymous_id,
                "paper_id": record.paper_id,
                "title": record.title,
                "published": record.published,
                "abstract": record.abstract,
                "url": record.url,
            }
        )
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def frozen_refs_path(run_dir: Path) -> Path:
    return run_dir / "frozen_refs.json"


def save_frozen_refs_bundle(run_dir: Path, bundle: FrozenRefsBundle) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = frozen_refs_path(run_dir)
    path.write_text(
        json.dumps(bundle.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_frozen_refs_bundle(run_dir: Path) -> FrozenRefsBundle | None:
    path = frozen_refs_path(run_dir)
    if not path.is_file():
        return None
    return FrozenRefsBundle.model_validate(json.loads(path.read_text(encoding="utf-8")))


def collect_frozen_seeds_from_default_run(
    results: list[PipelineResult],
    *,
    source_run_id: str,
    audit_path: Path | None = None,
    audit_paths: list[Path] | None = None,
) -> FrozenRefsBundle:
    """Build a frozen-refs bundle from a completed Default reconstruction run."""
    if not results:
        raise ValueError("Source Default run has no completed paper results")

    working = [result.model_copy(deep=True) for result in results]
    paths: list[Path] = []
    if audit_paths:
        paths.extend(audit_paths)
    if audit_path is not None and audit_path not in paths:
        paths.append(audit_path)
    for path in paths:
        working = hydrate_results_with_audit_references(working, path)

    papers: list[FrozenSeedPaper] = []
    missing: list[str] = []
    for result in working:
        if not is_reconstruction_mode(result.input_mode):
            raise ValueError(
                f"Source run contains non-reconstruction result "
                f"({result.seed_paper_id or result.seed_query})"
            )
        mode = normalize_reconstruction_mode(result.reconstruction_mode)
        if mode != ReconstructionMode.DEFAULT:
            # Allow older results that predate reconstruction_mode field (defaults to default).
            if result.reconstruction_mode not in (None, ReconstructionMode.DEFAULT, "default"):
                raise ValueError(
                    "Source run must be Default reconstruction "
                    f"(found {result.reconstruction_mode!r})"
                )

        seed_ref = (
            result.seed_query
            or result.seed_paper_id
            or result.seed_paper_title
            or ""
        ).strip()
        if not seed_ref:
            continue
        if not result.benchmark_cases and result.reference_context is None:
            # Failed seed with nothing usable — skip rather than block derive.
            continue

        context = result.reference_context
        if context is None or not context.references:
            missing.append(seed_ref)
            continue
        if not step_a_visible_entries(context):
            missing.append(seed_ref)
            continue

        # Prefer stored seed abstract / title on the result over thin context stubs.
        if result.seed_paper_abstract and context.target_paper is not None:
            context = context.model_copy(
                update={
                    "target_paper": context.target_paper.model_copy(
                        update={"abstract": result.seed_paper_abstract}
                    )
                }
            )
        if result.seed_paper_title and context.target_paper is not None:
            context = context.model_copy(
                update={
                    "target_paper": context.target_paper.model_copy(
                        update={"title": result.seed_paper_title}
                    )
                }
            )

        papers.append(
            FrozenSeedPaper(
                seed_ref=seed_ref,
                seed_paper_id=result.seed_paper_id or (
                    context.target_paper.paper_id if context.target_paper else ""
                ),
                seed_paper_title=result.seed_paper_title
                or (context.target_paper.title if context.target_paper else seed_ref),
                seed_paper_abstract=result.seed_paper_abstract
                or (context.target_paper.abstract if context.target_paper else ""),
                reference_context=context,
                refs_fingerprint=fingerprint_reference_context(context),
            )
        )

    if missing:
        raise ValueError(
            "Cannot derive Multi-agent: missing frozen Step-A refs for "
            f"{len(missing)} paper(s): {', '.join(missing[:5])}"
            + ("…" if len(missing) > 5 else "")
        )
    if not papers:
        raise ValueError("Source Default run has no papers with usable frozen refs")

    return FrozenRefsBundle(
        source_run_id=source_run_id,
        reconstruction_mode=ReconstructionMode.MULTI_AGENT,
        papers=papers,
    )
