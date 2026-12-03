"""Application configuration loaded from environment variables."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_professor.models.participants import MIN_PARTICIPANTS, build_participant_registry
from ai_professor.models.enums import HindSightSimilarityBackend


# Latest flagship models on OpenRouter (per provider).
DEFAULT_MODEL_IDS: dict[str, str] = {
    "deepseek": "deepseek/deepseek-v4-flash-0731",
    "gemini": "google/gemini-3.1-pro-preview",
    "gpt": "openai/gpt-5.6-sol-pro",
    "claude": "anthropic/claude-opus-4.8",
    "glm": "z-ai/glm-5.2",
    "qwen": "qwen/qwen3.8-max",
    "kimi": "moonshotai/kimi-k3",
}

# Generation Defaults (cost-efficient).
GENERATION_DEFAULT_MODEL_IDS: tuple[str, ...] = (
    "deepseek",
    "qwen",
    "kimi",
    "glm",
)

# Generation Best Models (stronger / reconstruction top-4 style pool).
GENERATION_BEST_MODEL_IDS: tuple[str, ...] = (
    "claude",
    "gpt",
    "kimi",
    "glm",
)

# Reconstruction Best Models / Multi-agent shared pool (idea + judge).
# Top-4 reconstruction match-rate models across evaluated domains.
RECONSTRUCTION_BEST_MODEL_IDS: tuple[str, ...] = (
    "claude",
    "gpt",
    "kimi",
    "glm",
)

# Back-compat alias: historical "best" often meant the default Generation pool.
BEST_MODEL_IDS = GENERATION_DEFAULT_MODEL_IDS


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: str = Field(..., alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        "https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )
    http_proxy: str | None = Field(None, alias="HTTP_PROXY")
    https_proxy: str | None = Field(None, alias="HTTPS_PROXY")
    semantic_scholar_api_key: str | None = Field(
        None,
        alias="SEMANTIC_SCHOLAR_API_KEY",
    )
    semantic_scholar_enabled: bool = Field(True, alias="SEMANTIC_SCHOLAR_ENABLED")
    semantic_scholar_min_interval_sec: float = Field(
        1.2,
        alias="SEMANTIC_SCHOLAR_MIN_INTERVAL_SEC",
        ge=0.5,
    )
    semantic_scholar_fail_fast_retries: int = Field(
        2,
        alias="SEMANTIC_SCHOLAR_FAIL_FAST_RETRIES",
        ge=1,
        le=5,
    )
    semantic_scholar_cooldown_sec: float = Field(
        300.0,
        alias="SEMANTIC_SCHOLAR_COOLDOWN_SEC",
        ge=60.0,
    )
    openalex_enabled: bool = Field(True, alias="OPENALEX_ENABLED")
    openalex_email: str | None = Field(None, alias="OPENALEX_EMAIL")
    openalex_api_key: str | None = Field(None, alias="OPENALEX_API_KEY")
    crossref_email: str | None = Field(
        None,
        alias="CROSSREF_MAILTO",
        description=(
            "Contact email for the Crossref 'polite pool' (higher rate limits). "
            "Sent via the User-Agent mailto per Crossref etiquette."
        ),
    )
    dblp_enabled: bool = Field(True, alias="DBLP_ENABLED")
    openreview_enabled: bool = Field(True, alias="OPENREVIEW_ENABLED")
    openreview_cookie: str | None = Field(
        None,
        alias="OPENREVIEW_COOKIE",
        description=(
            "Optional Cookie header value for OpenReview PDF downloads. "
            "Use when openreview.net serves a browser challenge (403) to this host."
        ),
    )
    reference_resolution_delay_sec: float = Field(
        0.35,
        alias="REFERENCE_RESOLUTION_DELAY_SEC",
        ge=0.0,
        le=5.0,
    )
    reference_resolution_cache_enabled: bool = Field(
        True,
        alias="REFERENCE_RESOLUTION_CACHE_ENABLED",
    )
    reference_resolution_concurrency: int = Field(
        1,
        alias="REFERENCE_RESOLUTION_CONCURRENCY",
        ge=1,
        le=32,
        description=(
            "Number of references resolved in parallel per paper. 1 keeps the "
            "original sequential behavior. Higher values overlap slow per-source "
            "lookups (arXiv sleeps, DBLP/OpenReview searches); results are "
            "order-preserving and identical to sequential resolution."
        ),
    )
    reconstruction_judge_concurrency: int = Field(
        1,
        alias="RECONSTRUCTION_JUDGE_CONCURRENCY",
        ge=1,
        le=6,
        description=(
            "Number of judge models evaluated in parallel for each proposer. "
            "Results and audit events retain configured judge order."
        ),
    )
    multi_agent_slot_concurrency: int = Field(
        5,
        alias="MULTI_AGENT_SLOT_CONCURRENCY",
        ge=1,
        le=5,
        description="Parallel slot tournaments for Multi-agent reconstruction (slots 1..5).",
    )
    multi_agent_step_a_concurrency: int = Field(
        4,
        alias="MULTI_AGENT_STEP_A_CONCURRENCY",
        ge=1,
        le=8,
        description="Parallel Step A hypothesis generation across models.",
    )
    multi_agent_review_concurrency: int = Field(
        8,
        alias="MULTI_AGENT_REVIEW_CONCURRENCY",
        ge=1,
        le=32,
        description=(
            "Parallel reviewer calls within a Multi-agent slot "
            "(across candidates and their n-1 reviewers)."
        ),
    )
    multi_agent_swiss_match_concurrency: int = Field(
        4,
        alias="MULTI_AGENT_SWISS_MATCH_CONCURRENCY",
        ge=1,
        le=8,
        description="Parallel Swiss head-to-head matches within a round.",
    )
    multi_agent_swiss_ballot_concurrency: int = Field(
        8,
        alias="MULTI_AGENT_SWISS_BALLOT_CONCURRENCY",
        ge=1,
        le=16,
        description="Parallel judge ballots (A/B and B/A) within a Swiss match.",
    )
    generation_session_concurrency: int = Field(
        4,
        alias="GENERATION_SESSION_CONCURRENCY",
        ge=1,
        le=8,
        description=(
            "Number of Generation proposer sessions to run in parallel. "
            "1 keeps the original sequential session order with per-session checkpoints."
        ),
    )
    generation_review_concurrency: int = Field(
        8,
        alias="GENERATION_REVIEW_CONCURRENCY",
        ge=1,
        le=32,
        description=(
            "Parallel reviewer / gate-ballot calls within a Generation idea cycle."
        ),
    )
    generation_swiss_match_concurrency: int = Field(
        4,
        alias="GENERATION_SWISS_MATCH_CONCURRENCY",
        ge=1,
        le=8,
        description="Parallel Swiss head-to-head matches within a Generation tournament round.",
    )
    generation_swiss_ballot_concurrency: int = Field(
        8,
        alias="GENERATION_SWISS_BALLOT_CONCURRENCY",
        ge=1,
        le=16,
        description="Parallel judge ballots (A/B and B/A) within a Generation Swiss match.",
    )
    max_debate_rounds: int = Field(3, alias="MAX_DEBATE_ROUNDS", ge=1, le=10)
    evidence_search_max_results: int = Field(
        30,
        alias="EVIDENCE_SEARCH_MAX_RESULTS",
        ge=10,
        le=100,
    )
    evidence_similarity_backend: HindSightSimilarityBackend = Field(
        HindSightSimilarityBackend.KEYWORD,
        alias="EVIDENCE_SIMILARITY_BACKEND",
    )
    hindsight_ground_truth_days: int = Field(
        30,
        alias="HINDSIGHT_GROUND_TRUTH_DAYS",
        ge=1,
        le=3650,
    )
    hindsight_similarity_backend: HindSightSimilarityBackend = Field(
        HindSightSimilarityBackend.SPECTER2,
        alias="HINDSIGHT_SIMILARITY_BACKEND",
    )
    hindsight_similarity_threshold: float | None = Field(
        default=None,
        alias="HINDSIGHT_SIMILARITY_THRESHOLD",
        ge=0.05,
        le=1.0,
    )
    hindsight_embedding_model: str = Field(
        "allenai/specter2_base",
        alias="HINDSIGHT_EMBEDDING_MODEL",
    )
    hindsight_embedding_adapter: str = Field(
        "allenai/specter2_proximity",
        alias="HINDSIGHT_EMBEDDING_ADAPTER",
    )
    hindsight_embedding_device: str = Field("cpu", alias="HINDSIGHT_EMBEDDING_DEVICE")
    hindsight_embedding_cache_size: int = Field(
        4096,
        alias="HINDSIGHT_EMBEDDING_CACHE_SIZE",
        ge=128,
        le=100_000,
    )
    hindsight_embedding_batch_size: int = Field(
        32,
        alias="HINDSIGHT_EMBEDDING_BATCH_SIZE",
        ge=1,
        le=128,
    )
    # Large spill only (> threshold). Routine logs stay under log_output_dir.
    data_output_dir: Path = Field(
        Path("data_output"),
        alias="DATA_OUTPUT_DIR",
    )
    large_output_threshold_bytes: int = Field(
        104_857_600,  # 100 MiB
        alias="LARGE_OUTPUT_THRESHOLD_BYTES",
        ge=1024,
    )
    log_output_dir: Path = Field(
        Path("logs"),
        alias="LOG_OUTPUT_DIR",
    )

    @property
    def large_artifacts_output_dir(self) -> Path:
        """Directory for payloads exceeding LARGE_OUTPUT_THRESHOLD_BYTES."""
        return self.data_output_dir / "artifacts"

    deepseek_model: str = Field(DEFAULT_MODEL_IDS["deepseek"], alias="DEEPSEEK_MODEL")
    gemini_model: str = Field(DEFAULT_MODEL_IDS["gemini"], alias="GEMINI_MODEL")
    gpt_model: str = Field(DEFAULT_MODEL_IDS["gpt"], alias="GPT_MODEL")
    claude_model: str = Field(DEFAULT_MODEL_IDS["claude"], alias="CLAUDE_MODEL")
    glm_model: str = Field(DEFAULT_MODEL_IDS["glm"], alias="GLM_MODEL")
    qwen_model: str = Field(DEFAULT_MODEL_IDS["qwen"], alias="QWEN_MODEL")
    kimi_model: str = Field(DEFAULT_MODEL_IDS["kimi"], alias="KIMI_MODEL")
    reconstruction_judge_model: str = Field(
        DEFAULT_MODEL_IDS["claude"],
        alias="RECONSTRUCTION_JUDGE_MODEL",
    )

    default_per_model_budget_usd: float = Field(
        1.0,
        alias="DEFAULT_PER_MODEL_BUDGET_USD",
        ge=0.0,
        description="Default USD budget per model for each run; UI may override.",
    )

    # --- X / Nature X automation ---
    x_api_key: str | None = Field(None, alias="X_API_KEY")
    x_api_secret: str | None = Field(None, alias="X_API_SECRET")
    x_bearer_token: str | None = Field(None, alias="X_BEARER_TOKEN")
    x_access_token: str | None = Field(None, alias="X_ACCESS_TOKEN")
    x_access_token_secret: str | None = Field(None, alias="X_ACCESS_TOKEN_SECRET")
    nature_x_enabled: bool = Field(True, alias="NATURE_X_ENABLED")
    nature_x_username: str = Field("Nature", alias="NATURE_X_USERNAME")
    nature_x_poll_interval_sec: int = Field(
        3600,
        alias="NATURE_X_POLL_INTERVAL_SEC",
        ge=60,
        description="How often to poll @Nature for new research-paper posts.",
    )
    nature_x_poll_max_results: int = Field(20, alias="NATURE_X_POLL_MAX_RESULTS", ge=5, le=100)
    nature_x_daily_limit: int = Field(3, alias="NATURE_X_DAILY_LIMIT", ge=0, le=50)
    nature_x_per_model_budget_usd: float = Field(1.0, alias="NATURE_X_PER_MODEL_BUDGET_USD", ge=0.0)
    nature_x_auto_budget_bump_usd: float = Field(1.0, alias="NATURE_X_AUTO_BUDGET_BUMP_USD", ge=0.0)
    nature_x_total_cost_gate_usd: float = Field(
        10.0,
        alias="NATURE_X_TOTAL_COST_GATE_USD",
        ge=0.0,
        description="Auto budget bumps stop once run total cost reaches this gate.",
    )
    nature_x_state_path: Path = Field(
        Path("data/nature_x/state.json"),
        alias="NATURE_X_STATE_PATH",
    )

    @property
    def proxy_url(self) -> str | None:
        return self.https_proxy or self.http_proxy

    def _model_id_for_slot(self, slot: str) -> str:
        return {
            "deepseek": self.deepseek_model,
            "gemini": self.gemini_model,
            "gpt": self.gpt_model,
            "claude": self.claude_model,
            "glm": self.glm_model,
            "qwen": self.qwen_model,
            "kimi": self.kimi_model,
        }[slot]

    @property
    def model_registry(self) -> dict[str, str]:
        # Generation Defaults registry for CLI / unset model lists.
        return {slot: self._model_id_for_slot(slot) for slot in GENERATION_DEFAULT_MODEL_IDS}

    @property
    def default_model_ids(self) -> list[str]:
        return [self._model_id_for_slot(slot) for slot in GENERATION_DEFAULT_MODEL_IDS]

    @property
    def generation_best_model_ids(self) -> list[str]:
        return [self._model_id_for_slot(slot) for slot in GENERATION_BEST_MODEL_IDS]

    @property
    def reconstruction_default_model_ids(self) -> list[str]:
        return [self.deepseek_model]

    @property
    def reconstruction_best_model_ids(self) -> list[str]:
        # Best Models presets for Reconstruction idea + judge pickers.
        return [self._model_id_for_slot(slot) for slot in RECONSTRUCTION_BEST_MODEL_IDS]

    def registry_for_models(
        self,
        model_ids: list[str] | None,
        *,
        min_participants: int = MIN_PARTICIPANTS,
    ) -> dict[str, str]:
        if model_ids is None:
            return self.model_registry
        return build_participant_registry(model_ids, min_participants=min_participants)

    @property
    def effective_hindsight_similarity_threshold(self) -> float:
        if self.hindsight_similarity_threshold is not None:
            return self.hindsight_similarity_threshold
        if self.hindsight_similarity_backend == HindSightSimilarityBackend.SPECTER2:
            return 0.9
        return 0.35


def get_settings() -> Settings:
    return Settings()
