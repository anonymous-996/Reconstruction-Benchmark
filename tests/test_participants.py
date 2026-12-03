from ai_professor.models.participants import build_participant_registry, normalize_model_id


def test_normalize_model_id_preserves_router_prefix() -> None:
    assert normalize_model_id("~moonshotai/kimi-latest") == "~moonshotai/kimi-latest"


def test_normalize_model_id_trims_whitespace() -> None:
    assert normalize_model_id("  openai/gpt-5  ") == "openai/gpt-5"


def test_build_participant_registry_allows_duplicate_models() -> None:
    model_id = "deepseek/deepseek-v4-pro"
    registry = build_participant_registry([model_id, model_id, model_id, model_id])
    assert len(registry) == 4
    assert set(registry.values()) == {model_id}
    assert len(set(registry.keys())) == 4
