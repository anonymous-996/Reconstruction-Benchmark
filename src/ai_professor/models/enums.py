"""Shared enumerations."""

from enum import StrEnum


class ModelSlot(StrEnum):
    DEEPSEEK = "deepseek"
    GEMINI = "gemini"
    GPT = "gpt"
    CLAUDE = "claude"


class ImportanceLevel(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class EvaluationVerdict(StrEnum):
    """Whether a novelty/feasibility evaluation passes."""

    PASS = "pass"
    FAIL = "fail"


# Backward-compatible alias for older imports and audit logs.
ChallengeVerdict = EvaluationVerdict


def normalize_evaluation_verdict(value: object) -> EvaluationVerdict:
    if isinstance(value, EvaluationVerdict):
        return value
    if value is None:
        return EvaluationVerdict.FAIL
    text = str(value).strip().lower()
    # Empty / placeholder strings: treat as fail so incomplete LLM JSON cannot
    # masquerade as an explicit pass.
    if text in {"", "none", "null", "unknown", "n/a", "na"}:
        return EvaluationVerdict.FAIL
    if text in {"pass", "passed"}:
        return EvaluationVerdict.PASS
    if text in {"fail", "not_passed", "not passed"}:
        return EvaluationVerdict.FAIL
    # Legacy challenge verdicts (inverted semantics).
    if text == "upheld":
        return EvaluationVerdict.FAIL
    if text == "failed":
        return EvaluationVerdict.PASS
    raise ValueError(f"Invalid evaluation verdict: {value}")


class GateVote(StrEnum):
    PASS = "pass"
    FAIL = "fail"


class InputMode(StrEnum):
    GENERATION = "generation"
    RECONSTRUCTION = "reconstruction"


_INPUT_MODE_ALIASES: dict[str, InputMode] = {
    "generation": InputMode.GENERATION,
    "seed_paper": InputMode.GENERATION,
    "reconstruction": InputMode.RECONSTRUCTION,
    "reference_pipeline": InputMode.RECONSTRUCTION,
}


def normalize_input_mode(value: str | InputMode | None) -> InputMode:
    if isinstance(value, InputMode):
        return value
    if value is None:
        return InputMode.GENERATION
    text = str(value).strip().lower()
    # Older run_started payloads may omit input_mode; treat blank as generation.
    if text in {"", "none", "null"}:
        return InputMode.GENERATION
    try:
        return _INPUT_MODE_ALIASES[text]
    except KeyError as exc:
        raise ValueError(f"Invalid input mode: {value}") from exc


def is_reconstruction_mode(value: str | InputMode | None) -> bool:
    return normalize_input_mode(value) == InputMode.RECONSTRUCTION


class ReconstructionMode(StrEnum):
    """Protocol used when input_mode is reconstruction."""

    DEFAULT = "default"
    MULTI_AGENT = "multi_agent"


_RECONSTRUCTION_MODE_ALIASES: dict[str, ReconstructionMode] = {
    "default": ReconstructionMode.DEFAULT,
    "single": ReconstructionMode.DEFAULT,
    "single_model": ReconstructionMode.DEFAULT,
    "multi_agent": ReconstructionMode.MULTI_AGENT,
    "multi-agent": ReconstructionMode.MULTI_AGENT,
    "multiagent": ReconstructionMode.MULTI_AGENT,
}


def normalize_reconstruction_mode(value: str | ReconstructionMode | None) -> ReconstructionMode:
    if value is None:
        return ReconstructionMode.DEFAULT
    if isinstance(value, ReconstructionMode):
        return value
    text = str(value).strip().lower()
    try:
        return _RECONSTRUCTION_MODE_ALIASES[text]
    except KeyError as exc:
        raise ValueError(f"Invalid reconstruction mode: {value}") from exc


def is_multi_agent_reconstruction(
    input_mode: str | InputMode | None,
    reconstruction_mode: str | ReconstructionMode | None,
) -> bool:
    # Older persisted run_started payloads may omit input_mode; treat as not multi-agent.
    if input_mode is None:
        return False
    return (
        is_reconstruction_mode(input_mode)
        and normalize_reconstruction_mode(reconstruction_mode) == ReconstructionMode.MULTI_AGENT
    )


class EvaluationMode(StrEnum):
    DEFAULT = "default"
    HINDSIGHT = "hindsight"
    X = "x"


def normalize_evaluation_mode(value: str | EvaluationMode | None) -> EvaluationMode:
    if value is None:
        return EvaluationMode.DEFAULT
    if isinstance(value, EvaluationMode):
        return value
    text = str(value).strip().lower()
    try:
        return EvaluationMode(text)
    except ValueError as exc:
        raise ValueError(f"Invalid evaluation mode: {value}") from exc


class HindSightSimilarityBackend(StrEnum):
    KEYWORD = "keyword"
    SPECTER2 = "specter2"
