"""Tests for novelty/feasibility evaluation verdicts."""

from ai_professor.models.enums import EvaluationVerdict, normalize_evaluation_verdict
from ai_professor.models.schemas import FeasibilityAssessment, NoveltyAssessment


def test_normalize_new_verdicts() -> None:
    assert normalize_evaluation_verdict("pass") == EvaluationVerdict.PASS
    assert normalize_evaluation_verdict("fail") == EvaluationVerdict.FAIL


def test_normalize_legacy_challenge_verdicts() -> None:
    assert normalize_evaluation_verdict("upheld") == EvaluationVerdict.FAIL
    assert normalize_evaluation_verdict("failed") == EvaluationVerdict.PASS


def test_normalize_missing_or_empty_defaults_to_fail() -> None:
    assert normalize_evaluation_verdict(None) == EvaluationVerdict.FAIL
    assert normalize_evaluation_verdict("") == EvaluationVerdict.FAIL
    assert normalize_evaluation_verdict("unknown") == EvaluationVerdict.FAIL


def test_schema_accepts_legacy_verdict_strings() -> None:
    novelty = NoveltyAssessment.model_validate(
        {
            "verdict": "failed",
            "rationale": "Residual delta is substantial.",
        }
    )
    assert novelty.verdict == EvaluationVerdict.PASS

    feasibility = FeasibilityAssessment.model_validate(
        {
            "verdict": "upheld",
            "rationale": "Missing prerequisite.",
        }
    )
    assert feasibility.verdict == EvaluationVerdict.FAIL


def test_assessment_rationale_defaults_when_omitted() -> None:
    feasibility = FeasibilityAssessment.model_validate(
        {
            "verdict": "pass",
            "ready_building_blocks": ["ref-001"],
            "missing_building_blocks": ["need to be constructed"],
        }
    )
    assert feasibility.rationale == ""
    assert feasibility.verdict == EvaluationVerdict.PASS

    novelty = NoveltyAssessment.model_validate({"verdict": "pass"})
    assert novelty.rationale == ""


def test_incomplete_assessment_payload_defaults_verdict_to_fail() -> None:
    assert FeasibilityAssessment.model_validate({}).verdict == EvaluationVerdict.FAIL
    assert NoveltyAssessment.model_validate({}).verdict == EvaluationVerdict.FAIL
    assert (
        FeasibilityAssessment.model_validate({"verdict": None}).verdict
        == EvaluationVerdict.FAIL
    )
    assert (
        FeasibilityAssessment.model_validate({"verdict": ""}).verdict
        == EvaluationVerdict.FAIL
    )
