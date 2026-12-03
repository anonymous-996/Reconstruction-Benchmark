"""Persisted UI preferences shared across browser sessions."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


class UiPreferencesStore:
    def __init__(self, runs_dir: Path) -> None:
        self._path = runs_dir / ".ui_preferences.json"
        self._lock = threading.Lock()
        self._favorites: set[str] = set()
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read UI preferences at %s: %s", self._path, exc)
            return
        if not isinstance(payload, dict):
            return
        favorites = payload.get("run_favorites")
        if isinstance(favorites, list):
            self._favorites = {str(run_id) for run_id in favorites if run_id}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"run_favorites": sorted(self._favorites)}
        self._path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_run_favorites(self) -> list[str]:
        with self._lock:
            return sorted(self._favorites)

    def set_run_favorites(self, favorites: Iterable[str]) -> list[str]:
        with self._lock:
            self._favorites = {
                str(run_id).strip() for run_id in favorites if str(run_id).strip()
            }
            self._save()
            return sorted(self._favorites)

    def remove_run_favorite(self, run_id: str) -> None:
        cleaned = run_id.strip()
        if not cleaned:
            return
        with self._lock:
            if cleaned in self._favorites:
                self._favorites.remove(cleaned)
                self._save()
