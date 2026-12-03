"""Persistent cache for bibliography reference resolution."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from ai_professor.models.schemas import PaperRecord
from ai_professor.search.reference_normalization import normalize_reference_query

_CACHE_FILENAME = "reference_resolution_cache.json"
_MISSING = object()


class ReferenceResolutionCache:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, object]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._path.is_file():
            try:
                payload = json.loads(self._path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                payload = {}
            if isinstance(payload, dict):
                self._entries = {
                    str(key): value
                    for key, value in payload.items()
                    if isinstance(value, dict)
                }
        self._loaded = True

    @staticmethod
    def cache_key(query: str) -> str:
        normalized = normalize_reference_query(query)
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return digest[:40]

    def get(self, query: str) -> PaperRecord | None | object:
        key = self.cache_key(query)
        with self._lock:
            self._ensure_loaded()
            payload = self._entries.get(key, _MISSING)
        if payload is _MISSING:
            return _MISSING
        if payload.get("miss"):
            return None
        record_payload = payload.get("record")
        if not isinstance(record_payload, dict):
            return None
        return PaperRecord.model_validate(record_payload)

    def set(self, query: str, record: PaperRecord | None) -> None:
        key = self.cache_key(query)
        with self._lock:
            self._ensure_loaded()
            if record is None:
                self._entries[key] = {"miss": True}
            else:
                self._entries[key] = {
                    "record": record.model_dump(mode="json"),
                    "query_preview": normalize_reference_query(query)[:160],
                }
            self._persist_locked()

    def _persist_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


_cache_singleton: ReferenceResolutionCache | None = None
_cache_lock = threading.Lock()


def reset_reference_resolution_cache() -> None:
    global _cache_singleton
    with _cache_lock:
        _cache_singleton = None


def get_reference_resolution_cache(cache_dir: Path) -> ReferenceResolutionCache:
    global _cache_singleton
    with _cache_lock:
        if _cache_singleton is None:
            _cache_singleton = ReferenceResolutionCache(cache_dir / _CACHE_FILENAME)
        return _cache_singleton
