"""Tests for persisted UI preferences."""

from __future__ import annotations

from ai_professor.jobs.ui_preferences import UiPreferencesStore


def test_ui_preferences_store_round_trip(tmp_path) -> None:
    store = UiPreferencesStore(tmp_path)
    assert store.get_run_favorites() == []

    assert store.set_run_favorites(["run-b", "run-a"]) == ["run-a", "run-b"]
    assert store.get_run_favorites() == ["run-a", "run-b"]

    reloaded = UiPreferencesStore(tmp_path)
    assert reloaded.get_run_favorites() == ["run-a", "run-b"]


def test_ui_preferences_store_remove_favorite(tmp_path) -> None:
    store = UiPreferencesStore(tmp_path)
    store.set_run_favorites(["run-a", "run-b"])
    store.remove_run_favorite("run-a")
    assert store.get_run_favorites() == ["run-b"]
