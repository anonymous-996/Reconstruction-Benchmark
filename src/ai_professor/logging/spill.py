"""Spill oversized payloads to disk instead of keeping them inline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4


def payload_size_bytes(payload: Any) -> int:
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def maybe_spill_payload(
    payload: dict[str, Any],
    *,
    artifacts_dir: Path,
    label: str,
    threshold_bytes: int,
) -> dict[str, Any]:
    """Return payload unchanged if size <= threshold; otherwise spill to artifacts_dir (DATA_OUTPUT_DIR)."""
    size = payload_size_bytes(payload)
    if size <= threshold_bytes:
        return payload

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    safe_label = "".join(char if char.isalnum() or char in "-_" else "_" for char in label)
    filename = f"{safe_label}_{uuid4().hex[:8]}.json"
    target = artifacts_dir / filename
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    preview_raw = json.dumps(payload, ensure_ascii=False)
    preview = preview_raw[:800] + ("…" if len(preview_raw) > 800 else "")

    return {
        "_spilled": True,
        "_path": str(target),
        "_size_bytes": size,
        "_preview": preview,
    }


def resolve_spilled_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload.get("_spilled"):
        return payload
    path_value = payload.get("_path")
    if not path_value:
        return payload
    path = Path(str(path_value))
    if not path.is_file():
        return payload
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return payload
    return loaded if isinstance(loaded, dict) else payload
