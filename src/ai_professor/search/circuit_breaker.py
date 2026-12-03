"""Circuit breaker for unreliable external APIs."""

from __future__ import annotations

import threading
import time


class CircuitBreaker:
    def __init__(self, *, cooldown_seconds: float = 300.0) -> None:
        self._cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._opened_at: float | None = None
        self._consecutive_failures = 0

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return False
            if time.monotonic() - self._opened_at >= self._cooldown_seconds:
                self._opened_at = None
                self._consecutive_failures = 0
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None

    def record_failure(self, *, trip_threshold: int = 2) -> bool:
        """Record a failure. Returns True if the circuit just opened."""
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= trip_threshold and self._opened_at is None:
                self._opened_at = time.monotonic()
                return True
            return False
