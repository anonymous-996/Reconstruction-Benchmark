"""Parse seed paper lists from CSV uploads."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from ai_professor.config import Settings, get_settings

_TITLE_HEADERS = {"title", "paper", "paper_title", "seed", "seed_paper", "name"}
_SAFE_CSV_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class SavedCsvUpload:
    csv_id: str
    filename: str
    titles: list[str]
    path: Path


def parse_seed_papers_csv(content: str | bytes) -> list[str]:
    if isinstance(content, bytes):
        text = content.decode("utf-8-sig", errors="replace")
    else:
        text = content.lstrip("\ufeff")

    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("CSV file is empty")

    header = [cell.strip().lower() for cell in rows[0]]
    title_index: int | None = None
    for index, name in enumerate(header):
        if name in _TITLE_HEADERS:
            title_index = index
            break

    seeds: list[str] = []
    data_rows = rows[1:] if title_index is not None else rows

    if title_index is None:
        # Single-column or no header: use the last non-empty cell in each row.
        for row in data_rows:
            cells = [cell.strip() for cell in row if cell.strip()]
            if not cells:
                continue
            title = cells[-1]
            if title.lower() in _TITLE_HEADERS:
                continue
            seeds.append(title)
    else:
        for row in data_rows:
            if title_index >= len(row):
                continue
            title = row[title_index].strip()
            if title:
                seeds.append(title)

    if not seeds:
        raise ValueError("No paper titles found in CSV (expected a Title column or single-column titles)")

    deduped: list[str] = []
    seen: set[str] = set()
    for title in seeds:
        key = title.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(title)
    return deduped


def parse_seed_papers_csv_file(handle: BinaryIO) -> list[str]:
    raw = handle.read()
    return parse_seed_papers_csv(raw)


def csv_uploads_dir(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.data_output_dir / "uploads" / "csv"


def _csv_upload_dir(csv_id: str, settings: Settings | None = None) -> Path:
    return csv_uploads_dir(settings) / csv_id


def _csv_metadata_path(csv_id: str, settings: Settings | None = None) -> Path:
    return _csv_upload_dir(csv_id, settings) / "metadata.json"


def _safe_csv_filename(name: str) -> str:
    stem = Path(name).name.strip()
    if not stem or stem in {".", ".."}:
        return "seeds.csv"
    cleaned = _SAFE_CSV_NAME.sub("_", stem).strip("._")
    if not cleaned:
        return "seeds.csv"
    if not cleaned.lower().endswith(".csv"):
        cleaned = f"{cleaned}.csv"
    return cleaned


def save_uploaded_csv(
    data: bytes,
    filename: str,
    *,
    settings: Settings | None = None,
) -> SavedCsvUpload:
    if not data:
        raise ValueError("CSV file is empty")
    titles = parse_seed_papers_csv(data)
    settings = settings or get_settings()
    csv_id = uuid4().hex
    safe_name = _safe_csv_filename(filename)
    target_dir = _csv_upload_dir(csv_id, settings)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / safe_name
    file_path.write_bytes(data)
    metadata = {
        "csv_id": csv_id,
        "filename": safe_name,
        "original_filename": Path(filename).name.strip() or safe_name,
        "title_count": len(titles),
        "titles": titles,
    }
    _csv_metadata_path(csv_id, settings).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return SavedCsvUpload(
        csv_id=csv_id,
        filename=str(metadata["original_filename"]),
        titles=titles,
        path=file_path,
    )


def resolve_csv_file(csv_id: str, settings: Settings | None = None) -> tuple[Path, str]:
    cleaned = (csv_id or "").strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError("Invalid CSV upload id")
    metadata_path = _csv_metadata_path(cleaned, settings)
    if not metadata_path.exists():
        raise ValueError(f"Uploaded CSV not found: {cleaned}")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    filename = str(payload.get("filename") or "seeds.csv")
    display_name = str(payload.get("original_filename") or filename)
    file_path = _csv_upload_dir(cleaned, settings) / filename
    if not file_path.is_file():
        raise ValueError(f"Uploaded CSV file missing: {cleaned}")
    return file_path, display_name


def copy_csv_into_run_dir(
    csv_id: str,
    run_dir: Path,
    *,
    settings: Settings | None = None,
) -> tuple[Path, str] | None:
    try:
        source, display_name = resolve_csv_file(csv_id, settings)
    except ValueError:
        return None
    target_dir = run_dir / "seed_csv"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / source.name
    if not target.exists():
        target.write_bytes(source.read_bytes())
    meta = {
        "csv_id": csv_id,
        "filename": source.name,
        "original_filename": display_name,
    }
    (target_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target, display_name


def resolve_run_csv_meta(run_dir: Path) -> tuple[str | None, str | None]:
    """Return ``(csv_id, display_filename)`` from ``run_dir/seed_csv`` when present."""
    meta_path = run_dir / "seed_csv" / "metadata.json"
    if not meta_path.is_file():
        return None, None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None, None
    filename = str(payload.get("filename") or "").strip()
    display_name = str(payload.get("original_filename") or filename or "").strip() or None
    csv_id = str(payload.get("csv_id") or "").strip() or None
    if not csv_id and not display_name:
        return None, None
    return csv_id, display_name or "seeds.csv"


def resolve_run_csv_file(run_dir: Path) -> tuple[Path, str] | None:
    meta_path = run_dir / "seed_csv" / "metadata.json"
    if not meta_path.is_file():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    filename = str(payload.get("filename") or "").strip()
    display_name = str(payload.get("original_filename") or filename or "seeds.csv")
    if not filename:
        return None
    file_path = run_dir / "seed_csv" / filename
    if not file_path.is_file():
        return None
    return file_path, display_name
