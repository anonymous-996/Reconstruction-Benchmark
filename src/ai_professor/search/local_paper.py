"""Local paper upload, storage, and text extraction."""

from __future__ import annotations

import io
import json
import logging
import re
import time
from pathlib import Path
from uuid import uuid4

from pypdf import PdfReader

from ai_professor.config import Settings, get_settings
from ai_professor.models.schemas import PaperRecord
from ai_professor.search.arxiv_client import extract_arxiv_margin_publication_date

logger = logging.getLogger(__name__)

LOCAL_PREFIX = "local:"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".tex"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_ABSTRACT_CHARS = 12_000
# Title and abstract almost always appear in the first few pages; avoid full-document parsing on upload.
UPLOAD_PDF_PAGE_LIMIT = 4
UPLOAD_PDF_EXTENDED_PAGE_LIMIT = 10
UPLOAD_PDF_QUICK_PAGE_LIMIT = 2
UPLOAD_PDF_QUICK_EXTENDED_PAGE_LIMIT = 4
MIN_PARTIAL_ABSTRACT_CHARS = 80


def is_local_paper_ref(query: str) -> bool:
    return query.strip().lower().startswith(LOCAL_PREFIX)


def local_paper_id(query: str) -> str:
    return query.strip()[len(LOCAL_PREFIX) :].strip()


def uploads_dir(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.data_output_dir / "uploads"


def _upload_dir(upload_id: str, settings: Settings | None = None) -> Path:
    return uploads_dir(settings) / upload_id


def _metadata_path(upload_id: str, settings: Settings | None = None) -> Path:
    return _upload_dir(upload_id, settings) / "metadata.json"


def _safe_filename(name: str) -> str:
    stem = Path(name).name.strip()
    if not stem or stem in {".", ".."}:
        return "paper.pdf"
    return stem


def _read_text_bytes(data: bytes, *, suffix: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {suffix} file as text")


def _extract_pdf_text(data: bytes, *, max_pages: int | None = None) -> str:
    reader = PdfReader(io.BytesIO(data))
    return _extract_pdf_text_from_reader(reader, max_pages=max_pages)


def _extract_pdf_text_from_reader(
    reader: PdfReader,
    *,
    max_pages: int | None = None,
) -> str:
    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError("Could not extract text from PDF (it may be scanned or image-only)")

    limit = page_count if max_pages is None else min(max_pages, page_count)
    chunks: list[str] = []
    for index in range(limit):
        chunks.append(reader.pages[index].extract_text() or "")
    text = "\n".join(chunks).strip()
    if not text:
        raise ValueError("Could not extract text from PDF (it may be scanned or image-only)")
    return text


def _extract_pdf_text_for_upload_reader(reader: PdfReader, *, quick: bool = False) -> str:
    page_count = len(reader.pages)
    initial_limit = UPLOAD_PDF_QUICK_PAGE_LIMIT if quick else UPLOAD_PDF_PAGE_LIMIT
    extended_limit = (
        UPLOAD_PDF_QUICK_EXTENDED_PAGE_LIMIT if quick else UPLOAD_PDF_EXTENDED_PAGE_LIMIT
    )
    text = _extract_pdf_text_from_reader(
        reader,
        max_pages=min(initial_limit, page_count),
    )
    abstract = _extract_abstract(_normalize_whitespace(text))
    if len(abstract) >= MIN_PARTIAL_ABSTRACT_CHARS:
        return text

    if page_count <= initial_limit:
        return text

    extended_limit = min(extended_limit, page_count)
    if extended_limit <= initial_limit:
        return text

    return _extract_pdf_text_from_reader(reader, max_pages=extended_limit)


def _extract_pdf_text_for_upload(data: bytes, *, filename: str = "") -> str:
    del filename  # kept for call-site compatibility
    return _extract_pdf_text_for_upload_reader(PdfReader(io.BytesIO(data)))


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_title_words(text: str) -> str:
    text = text.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def _title_from_filename(filename: str) -> str:
    stem = Path(filename).stem.strip()
    if not stem:
        return "Uploaded paper"

    year_split = re.split(r"[-_]\d{4}[-_]", stem, maxsplit=1)
    if len(year_split) == 2:
        title_part = year_split[1].strip()
        if len(title_part) >= 12:
            return _normalize_title_words(title_part)

    author_split = re.match(r"(?i)^.+?\bet\s+al\.?\s*[-_]\s*(.+)$", stem)
    if author_split:
        title_part = author_split.group(1).strip()
        if len(title_part) >= 12:
            return _normalize_title_words(title_part)

    return _normalize_title_words(stem) or "Uploaded paper"


_JOURNAL_METADATA_RE = re.compile(
    r"(?i)"
    r"(?:\|\s*(?:volume|vol\.?)\s*\d+"
    r"|\b(?:volume|vol\.?)\s*\d+\s*\|"
    r"|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}\s*\|"
    r"|\b\d{1,4}\s*[–-]\s*\d{1,4}\s*$)"
)


def _looks_like_journal_metadata(line: str) -> bool:
    if line.count("|") >= 2:
        return True
    if "|" in line and re.search(r"(?i)\b(?:volume|vol\.?)\b", line):
        return True
    return bool(_JOURNAL_METADATA_RE.search(line))


def _looks_like_author_line(line: str) -> bool:
    lowered = line.lower()
    if "et al" in lowered:
        return True
    if line.count(",") >= 3 and len(line) < 160:
        return True
    return False


def _looks_like_body_fragment(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if _looks_like_page_or_citation_noise(stripped):
        return True
    if re.match(r"^[a-z]", stripped) and not re.match(r"^(e\.g\.|i\.e\.|vs\.)", stripped, re.I):
        return True
    if re.search(r"~?\d+(?:\.\d+)?\s*(?:ps|ns|ms|µs|μs|us|fs|nm|pm|kev|mev)\b", stripped, re.I):
        return True
    if re.search(r"\bfrom\s+~", stripped, re.I):
        return True
    if re.match(r"(?i)^(and|or|but|from|with|than|that|which|when|where|while|for|the)\s", stripped):
        return True
    if re.search(r"\b(samples?|increases?|decreases?|shows?|observed)\b", stripped, re.I) and re.search(
        r"\d", stripped
    ):
        return True
    return False


def _looks_like_page_or_citation_noise(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if re.fullmatch(r"[\d\s.\-,–…·]+", stripped):
        return True
    if re.search(r"\d{2,4}\s+\d{2,4}[.\s]*[.\-–…·]+\s*\d{2,4}", stripped):
        return True
    if re.fullmatch(r"\d{2,5}", stripped):
        return True
    letters = sum(char.isalpha() for char in stripped)
    digits = sum(char.isdigit() for char in stripped)
    if digits >= 3 and letters < 6 and len(stripped) <= 40:
        return True
    return False


def _filename_has_descriptive_pattern(filename: str) -> bool:
    stem = Path(filename).stem.strip()
    if not stem:
        return False
    if re.search(r"[-_]\d{4}[-_]", stem):
        parts = re.split(r"[-_]\d{4}[-_]", stem, maxsplit=1)
        if len(parts) == 2 and len(parts[1]) >= 12:
            return True
    alpha_count = sum(char.isalpha() for char in stem)
    return len(stem) >= 28 and alpha_count >= 18


def _title_from_pdf_metadata(reader: PdfReader) -> str | None:
    try:
        meta = reader.metadata
        if meta is None:
            return None
        raw_title = meta.title
        if not raw_title:
            return None
        title = _normalize_whitespace(str(raw_title))
        if len(title) < 8 or len(title) > 300:
            return None
        if _looks_like_body_fragment(title) or _looks_like_journal_metadata(title):
            return None
        return title
    except Exception:
        return None


def _resolve_upload_title(
    text: str,
    filename: str,
    *,
    suffix: str,
    pdf_reader: PdfReader | None = None,
) -> str:
    filename_title = _title_from_filename(filename)
    if suffix == ".pdf" and _filename_has_descriptive_pattern(filename):
        return filename_title

    if suffix == ".pdf" and pdf_reader is not None:
        meta_title = _title_from_pdf_metadata(pdf_reader)
        if meta_title:
            return meta_title

    return _guess_title(text, filename)


def _guess_title(text: str, filename: str) -> str:
    filename_title = _title_from_filename(filename)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    candidates: list[str] = []
    for line in lines[:20]:
        lowered = line.lower()
        if lowered in {"abstract", "introduction", "keywords"}:
            break
        if len(line) < 8 or len(line) > 220:
            continue
        if _looks_like_journal_metadata(line) or _looks_like_author_line(line):
            continue
        if _looks_like_body_fragment(line):
            continue
        candidates.append(line)

    if not candidates:
        return filename_title

    scored: list[tuple[float, str]] = []
    for index, line in enumerate(candidates[:5]):
        score = float(len(line))
        score -= index * 12
        if line.endswith("."):
            score -= 25
        if line.islower() or line.isupper():
            score -= 10
        scored.append((score, line))
    best = max(scored, key=lambda item: item[0])[1]

    if (
        len(filename_title) >= 20
        and (
            _looks_like_body_fragment(best)
            or len(best) < len(filename_title) * 0.55
        )
    ):
        return filename_title
    return best


def _extract_abstract(text: str) -> str:
    normalized = _normalize_whitespace(text)
    match = re.search(
        r"(?is)\babstract\b[:\s]*\n?(.*?)(?:\n\s*(?:keywords|index terms|1[\.\s]+introduction|introduction)\b)",
        normalized,
    )
    if match:
        abstract = match.group(1).strip()
        if len(abstract) >= 80:
            return abstract[:MAX_ABSTRACT_CHARS]

    lines = normalized.splitlines()
    body_lines: list[str] = []
    skipped_title = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if not skipped_title and len(stripped) <= 220:
            skipped_title = True
            continue
        if stripped.lower() in {"abstract", "introduction"}:
            continue
        body_lines.append(stripped)
        if sum(len(item) + 1 for item in body_lines) >= MAX_ABSTRACT_CHARS:
            break
    abstract = " ".join(body_lines).strip()
    if len(abstract) < 80:
        abstract = normalized[:MAX_ABSTRACT_CHARS]
    return abstract[:MAX_ABSTRACT_CHARS]


def _parse_local_paper_content(
    *,
    filename: str,
    suffix: str,
    text: str,
    pdf_reader: PdfReader | None,
    upload_id: str | None,
) -> PaperRecord:
    text = _normalize_whitespace(text)
    if not text:
        raise ValueError("Uploaded file contains no readable text")

    title = _resolve_upload_title(
        text,
        filename,
        suffix=suffix,
        pdf_reader=pdf_reader,
    )
    abstract = _extract_abstract(text)
    resolved_upload_id = upload_id or uuid4().hex
    paper_id = f"{LOCAL_PREFIX}{resolved_upload_id}"
    published: str | None = None
    if suffix == ".pdf":
        margin_date = extract_arxiv_margin_publication_date(text)
        if margin_date is not None:
            published = margin_date.isoformat()
    return PaperRecord(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        authors=[],
        published=published,
        url=None,
        source="local",
    )


def _validate_upload_size(size: int) -> None:
    if size > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB")


def _validate_upload_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{suffix or '(none)'}'. Supported: {supported}")
    return suffix


def parse_local_paper_path(
    path: Path,
    filename: str,
    *,
    upload_id: str | None = None,
) -> PaperRecord:
    _validate_upload_size(path.stat().st_size)
    suffix = _validate_upload_suffix(filename)
    quick_pdf = suffix == ".pdf" and _filename_has_descriptive_pattern(filename)

    pdf_reader: PdfReader | None = None
    if suffix == ".pdf":
        pdf_reader = PdfReader(str(path), strict=False)
        text = _extract_pdf_text_for_upload_reader(pdf_reader, quick=quick_pdf)
    else:
        text = _read_text_bytes(path.read_bytes(), suffix=suffix)

    return _parse_local_paper_content(
        filename=filename,
        suffix=suffix,
        text=text,
        pdf_reader=pdf_reader,
        upload_id=upload_id,
    )


def parse_local_paper_bytes(
    data: bytes,
    filename: str,
    *,
    upload_id: str | None = None,
) -> PaperRecord:
    _validate_upload_size(len(data))
    suffix = _validate_upload_suffix(filename)
    quick_pdf = suffix == ".pdf" and _filename_has_descriptive_pattern(filename)

    pdf_reader: PdfReader | None = None
    if suffix == ".pdf":
        pdf_reader = PdfReader(io.BytesIO(data), strict=False)
        text = _extract_pdf_text_for_upload_reader(pdf_reader, quick=quick_pdf)
    else:
        text = _read_text_bytes(data, suffix=suffix)

    return _parse_local_paper_content(
        filename=filename,
        suffix=suffix,
        text=text,
        pdf_reader=pdf_reader,
        upload_id=upload_id,
    )


def save_uploaded_paper(data: bytes, filename: str, settings: Settings | None = None) -> PaperRecord:
    settings = settings or get_settings()
    safe_name = _safe_filename(filename)
    upload_id = uuid4().hex
    started = time.perf_counter()

    # Parse from in-memory bytes once; avoid re-opening and re-parsing after write.
    record = parse_local_paper_bytes(data, safe_name, upload_id=upload_id)

    target_dir = _upload_dir(upload_id, settings)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / safe_name
    file_path.write_bytes(data)
    metadata = {
        "paper_id": record.paper_id,
        "title": record.title,
        "abstract": record.abstract,
        "authors": record.authors,
        "published": record.published,
        "url": record.url,
        "source": record.source,
        "filename": safe_name,
    }
    _metadata_path(upload_id, settings).write_text(
        json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    logger.info(
        "Saved upload %s (%s, %d bytes) in %.2fs",
        upload_id,
        safe_name,
        len(data),
        time.perf_counter() - started,
    )
    return record


def resolve_local_paper_file(upload_id: str, settings: Settings | None = None) -> tuple[Path, str]:
    if not upload_id:
        raise ValueError("Local paper upload id is required")
    metadata_path = _metadata_path(upload_id, settings)
    if not metadata_path.exists():
        raise ValueError(f"Uploaded paper not found: {LOCAL_PREFIX}{upload_id}")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    filename = str(payload.get("filename") or "paper.pdf")
    file_path = _upload_dir(upload_id, settings) / filename
    if not file_path.is_file():
        raise ValueError(f"Uploaded paper file missing: {LOCAL_PREFIX}{upload_id}")
    return file_path, filename


def media_type_for_filename(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".tex": "text/plain",
    }.get(ext, "application/octet-stream")


def resolve_local_paper(query: str, settings: Settings | None = None) -> PaperRecord:
    if not is_local_paper_ref(query):
        raise ValueError(f"Not a local paper reference: {query}")
    upload_id = local_paper_id(query)
    if not upload_id:
        raise ValueError("Local paper reference is missing an upload id")

    metadata_path = _metadata_path(upload_id, settings)
    if not metadata_path.exists():
        raise ValueError(f"Uploaded paper not found: {query}")

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    return PaperRecord.model_validate(payload)
