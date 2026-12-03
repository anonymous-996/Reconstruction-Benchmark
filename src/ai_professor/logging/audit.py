"""JSON Lines audit logger."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_professor.logging.spill import maybe_spill_payload
from ai_professor.models.schemas import AuditEvent


class AuditLogger:
    def __init__(
        self,
        run_id: str,
        log_path: Path,
        *,
        artifacts_dir: Path,
        threshold_bytes: int,
    ) -> None:
        self.run_id = run_id
        self.log_path = log_path
        self._artifacts_dir = artifacts_dir
        self._threshold_bytes = threshold_bytes
        self._lock = threading.Lock()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        stored_payload = maybe_spill_payload(
            payload,
            artifacts_dir=self._artifacts_dir,
            label=event_type,
            threshold_bytes=self._threshold_bytes,
        )
        event = AuditEvent(
            run_id=self.run_id,
            event_type=event_type,
            payload=stored_payload,
        )
        line = event.model_dump(mode="json")
        line["timestamp"] = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        return stored_payload
