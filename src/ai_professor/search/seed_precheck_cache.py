"""Persistent cache for reconstruction seed precheck results."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

_CACHE_FILENAME = "seed_precheck_cache.json"
_DEFAULT_TTL_SEC = 14 * 24 * 60 * 60


class SeedPrecheckCache:
    def __init__(self, path: Path, *, ttl_sec: int = _DEFAULT_TTL_SEC) -> None:
        self._path = path
        self._ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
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
    def cache_key(seed_ref: str) -> str:
        normalized = " ".join(seed_ref.strip().lower().split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return digest[:40]

    def get(self, seed_ref: str) -> dict[str, Any] | None:
        key = self.cache_key(seed_ref)
        now = time.time()
        with self._lock:
            self._ensure_loaded()
            payload = self._entries.get(key)
            if not payload:
                return None
            saved_at = float(payload.get("saved_at") or 0)
            if saved_at and now - saved_at > self._ttl_sec:
                del self._entries[key]
                self._persist_locked()
                return None
            result = payload.get("result")
            if not isinstance(result, dict):
                return None
            return dict(result)

    def set(self, seed_ref: str, result: dict[str, Any]) -> None:
        key = self.cache_key(seed_ref)
        stored = {
            key: value
            for key, value in result.items()
            if key != "index"
        }
        with self._lock:
            self._ensure_loaded()
            self._entries[key] = {
                "saved_at": time.time(),
                "seed_ref": seed_ref.strip()[:240],
                "result": stored,
            }
            self._persist_locked()

    def _persist_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


_cache_singleton: SeedPrecheckCache | None = None
_cache_lock = threading.Lock()


def reset_seed_precheck_cache() -> None:
    global _cache_singleton
    with _cache_lock:
        _cache_singleton = None


def get_seed_precheck_cache(cache_dir: Path) -> SeedPrecheckCache:
    global _cache_singleton
    with _cache_lock:
        if _cache_singleton is None:
            _cache_singleton = SeedPrecheckCache(cache_dir / _CACHE_FILENAME)
        return _cache_singleton
