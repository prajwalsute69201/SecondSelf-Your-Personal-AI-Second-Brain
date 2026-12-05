"""Capture pipeline utilities and ingestion adapters for SecondSelf.

Transforms plain text notes, web URLs, and local files into normalized raw
capture records persisted under ``raw/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

import config

logger = logging.getLogger(__name__)

SourceType = Literal["note", "link", "file"]

DEFAULT_REQUEST_TIMEOUT: int = 10
MAX_LINK_BYTES: int = 5 * 1024 * 1024  # 5 MB cap (CAP-08)
DEFAULT_USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36 SecondSelf/1.0"
)
TEXT_FILE_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".markdown"})


def utc_now_iso() -> str:
    """Return the current UTC timestamp as a timezone-aware ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def generate_capture_id(now: datetime | None = None) -> str:
    """Generate a sortable, collision-free capture ID (``YYYYMMDDTHHMMSSZ_<8hex>``)."""
    ts = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    short_hex = uuid.uuid4().hex[:8]
    return f"{ts.strftime('%Y%m%dT%H%M%SZ')}_{short_hex}"


def compute_content_hash(text: str) -> str:
    """Return ``sha256:<hex>`` computed over whitespace-normalized UTF-8 text."""
    normalized = " ".join(text.split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def is_duplicate(
    content_hash: str,
    raw_dir: Path | None = None,
) -> Path | None:
    """Scan ``raw/*.json`` for an existing capture matching *content_hash*.

    Returns the matching JSON file ``Path`` if found, or ``None`` otherwise.
    """
    target_dir = config.RAW_DIR if raw_dir is None else raw_dir
    if not target_dir.exists():
        return None

    for json_path in sorted(target_dir.glob("*.json")):
        try:
            record = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable raw capture %s: %s", json_path, exc)
            continue

        if isinstance(record, dict) and record.get("content_hash") == content_hash:
            return json_path

    return None


def sanitize_filename(filename: str) -> str:
    """Strip directory parts and replace unsafe filename characters with ``_``."""
    base_name = Path(filename.replace("\\", "/")).name
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", base_name)
    if safe_name in {"", ".", ".."}:
        return "file"
    return safe_name


def _decode_text_bytes(raw_bytes: bytes, preferred_encoding: str | None = None) -> str:
    """Decode bytes safely on Windows/Linux without raising ``UnicodeDecodeError``."""
    encodings: list[str] = []
    if preferred_encoding:
        encodings.append(preferred_encoding)
    encodings.extend(["utf-8", "cp1252"])

    seen: set[str] = set()
    for encoding in encodings:
        key = encoding.lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            return raw_bytes.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue

    return raw_bytes.decode("utf-8", errors="replace")


def _extract_pdf_bytes(raw_bytes: bytes, label: str) -> tuple[str, str]:
    """Return ``(extracted_text, pdf_title)`` from PDF bytes, or empty strings on failure."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [
            page_text.strip()
            for page in reader.pages
            if (page_text := page.extract_text() or "").strip()
        ]
        pdf_title = ""
        if reader.metadata and getattr(reader.metadata, "title", None):
            pdf_title = str(reader.metadata.title).strip()
        return "\n\n".join(pages), pdf_title
    except Exception as exc:
        logger.warning("PDF extraction failed for %s: %s", label, exc)
        return "", ""


def _is_http_url(value: str) -> bool:
    """Return True iff *value* is a whitespace-free ``http://`` or ``https://`` URL."""
    if not value or any(ch.isspace() for ch in value):
        return False
    if not value.lower().startswith(("http://", "https://")):
        return False
    parsed = urlparse(value)
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _url_path_tokens(url: str) -> str:
    """Extract human-readable words from a URL's path for fallback titles/context."""
    parsed = urlparse(url)
    path = unquote(parsed.path).strip("/")
    if not path:
        return ""
    tokens = [tok for tok in re.split(r"[/_\-.]+", path) if tok]
    return " ".join(tokens)


def detect_source_type(
    target: str,
    explicit_type: str | None = None,
) -> SourceType:
    """Detect whether *target* is a ``note``, ``link``, or ``file``."""
    if explicit_type is not None:
        normalized = explicit_type.strip().lower()
        if normalized not in {"note", "link", "file"}:
            raise ValueError(
                f"Invalid source type {explicit_type!r}; expected 'note', 'link', or 'file'."
            )
        return normalized  # type: ignore[return-value]

    stripped = target.strip()
    if not stripped:
        raise ValueError("Capture target cannot be empty or whitespace-only.")

    if _is_http_url(stripped):
        return "link"

    # Use is_file() rather than exists() so directory names like "DOCS" stay notes (CAP-02).
    try:
        if Path(stripped).is_file():
            return "file"
    except (OSError, ValueError):
        pass

    return "note"


def extract_note(text: str) -> dict[str, Any]:
    """Normalize plain-text note content and derive a first-line ``title_hint``."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        raise ValueError("Note content cannot be empty or whitespace-only.")

    first_line = next(
        (ln.strip().lstrip("#").strip() for ln in cleaned.splitlines() if ln.strip()),
        "",
    )
    if len(first_line) > 80:
        title_hint = first_line[:77].rstrip() + "..."
    else:
        title_hint = first_line or "Untitled Note"

    return {
        "raw_content": text,
        "extracted_text": cleaned,
        "title_hint": title_hint,
        "asset_path": None,
        "last_error": None,
    }


def _read_bounded_response(response: requests.Response, max_bytes: int) -> bytes:
    """Read up to *max_bytes* from a streamed HTTP response."""
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_content(chunk_size=65536):
        if not chunk:
            continue
        remaining = max_bytes - total
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            logger.warning(
                "Response from %s exceeded %d bytes; truncating.",
                response.url,
                max_bytes,
            )
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def _clean_html_document(html_text: str, url: str) -> tuple[str, str]:
    """Extract ``(extracted_text, title_hint)`` from HTML, supplementing low-signal SPAs."""
    soup = BeautifulSoup(html_text, "html.parser")

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    meta_desc = ""
    for attrs in ({"name": "description"}, {"property": "og:description"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            meta_desc = str(tag["content"]).strip()
            break

    for element in soup(["script", "style", "nav", "footer", "noscript"]):
        element.decompose()

    raw_lines = soup.get_text(separator="\n").splitlines()
    cleaned_lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in raw_lines
    ]
    body_text = "\n".join(line for line in cleaned_lines if line)

    tokens = _url_path_tokens(url)
    host = urlparse(url).netloc
    title_hint = title or tokens or host or url

    parts: list[str] = []
    if title:
        parts.append(title)
    if meta_desc:
        parts.append(meta_desc)
    if body_text:
        parts.append(body_text)

    # Supplement low-signal SPA pages with URL context so classification still works (CAP-06).
    if len(body_text) < 80:
        parts.append(f"Source URL: {url}")
        if tokens:
            parts.append(f"URL keywords: {tokens}")

    extracted_text = "\n\n".join(dict.fromkeys(p for p in parts if p))
    return extracted_text or f"Source URL: {url}", title_hint


def extract_link(url: str, timeout: int = DEFAULT_REQUEST_TIMEOUT) -> dict[str, Any]:
    """Fetch a web URL and extract readable text, falling back gracefully on errors."""
    cleaned_url = url.strip()
    if not _is_http_url(cleaned_url):
        raise ValueError(f"Invalid HTTP/HTTPS URL: {url!r}")

    last_error: str | None = None
    tokens = _url_path_tokens(cleaned_url)
    host = urlparse(cleaned_url).netloc

    try:
        response = requests.get(
            cleaned_url,
            timeout=timeout,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            stream=True,
            allow_redirects=True,
        )
        response.raise_for_status()
        raw_bytes = _read_bounded_response(response, MAX_LINK_BYTES)
        content_type = response.headers.get("Content-Type", "").lower()

        if "application/pdf" in content_type or (
            "application/octet-stream" in content_type
            and urlparse(cleaned_url).path.lower().endswith(".pdf")
        ):
            pdf_text, pdf_title = _extract_pdf_bytes(raw_bytes, cleaned_url)
            title_hint = pdf_title or tokens or host or cleaned_url
            if pdf_text.strip():
                extracted_text = pdf_text
            else:
                extracted_text = (
                    f"PDF URL: {cleaned_url}\n"
                    "PDF text extraction unavailable (scanned or protected)."
                )
        elif "text/plain" in content_type or "text/markdown" in content_type:
            extracted_text = _decode_text_bytes(raw_bytes, response.encoding).strip()
            if not extracted_text:
                extracted_text = f"Source URL: {cleaned_url}"
            title_hint = tokens or host or cleaned_url
        elif (
            "text/html" in content_type
            or "application/xhtml+xml" in content_type
            or not content_type
        ):
            html_text = _decode_text_bytes(
                raw_bytes, response.encoding or response.apparent_encoding
            )
            extracted_text, title_hint = _clean_html_document(html_text, cleaned_url)
        else:
            title_hint = tokens or host or cleaned_url
            extracted_text = (
                f"Remote resource: {cleaned_url} "
                f"(Content-Type: {content_type}, size: {len(raw_bytes)} bytes)"
            )

    except requests.RequestException as exc:
        logger.warning("Failed to fetch URL %s: %s", cleaned_url, exc)
        last_error = str(exc)
        title_hint = tokens or host or cleaned_url
        fallback_parts = [f"URL: {cleaned_url}"]
        if tokens:
            fallback_parts.append(f"Topic keywords: {tokens}")
        fallback_parts.append(f"Fetch error: {last_error}")
        extracted_text = "\n".join(fallback_parts)

    return {
        "raw_content": cleaned_url,
        "extracted_text": extracted_text,
        "title_hint": title_hint,
        "asset_path": None,
        "last_error": last_error,
    }


def extract_file(
    file_path: Path | str,
    capture_id: str | None = None,
    assets_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy a local file into ``raw/assets/`` and extract its readable text."""
    src_path = Path(file_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"File not found: {src_path}")

    cid = capture_id or generate_capture_id()
    target_assets_dir = config.RAW_ASSETS_DIR if assets_dir is None else assets_dir
    target_assets_dir.mkdir(parents=True, exist_ok=True)

    safe_name = sanitize_filename(src_path.name)
    dest_path = target_assets_dir / f"{cid}_{safe_name}"
    if src_path.resolve() != dest_path.resolve():
        shutil.copy2(src_path, dest_path)

    try:
        rel_asset_path = dest_path.relative_to(config.BASE_DIR).as_posix()
    except ValueError:
        rel_asset_path = dest_path.as_posix()

    ext = src_path.suffix.lower()
    size_bytes = dest_path.stat().st_size
    fallback_title = (
        src_path.stem.replace("_", " ").replace("-", " ").strip() or src_path.name
    )
    title_hint = fallback_title

    if ext in TEXT_FILE_EXTENSIONS:
        decoded = _decode_text_bytes(dest_path.read_bytes()).strip()
        extracted_text = decoded or f"Text file: {src_path.name} ({size_bytes} bytes)"
    elif ext == ".pdf":
        pdf_text, pdf_title = _extract_pdf_bytes(dest_path.read_bytes(), src_path.name)
        if pdf_title:
            title_hint = pdf_title
        if pdf_text.strip():
            extracted_text = pdf_text
        else:
            logger.warning(
                "No extractable text found in PDF %s (scanned or protected).",
                src_path.name,
            )
            extracted_text = (
                f"PDF file: {src_path.name} ({size_bytes} bytes). "
                "PDF text extraction unavailable (scanned or protected)."
            )
    else:
        extracted_text = (
            f"Binary file attachment: {src_path.name} "
            f"(type: {ext or 'unknown'}, size: {size_bytes} bytes)"
        )

    return {
        "raw_content": src_path.name,
        "extracted_text": extracted_text,
        "title_hint": title_hint,
        "asset_path": rel_asset_path,
        "last_error": None,
    }


def _resolve_file_origin(file_path: Path) -> str:
    """Return a portable POSIX representation of *file_path* for ``source_origin``."""
    try:
        return file_path.resolve().relative_to(config.BASE_DIR.resolve()).as_posix()
    except ValueError:
        return file_path.as_posix()


def capture(
    target: str,
    source_type: str | None = None,
    title: str | None = None,
    force: bool = False,
    source_origin: str = "cli",
    raw_dir: Path | None = None,
    assets_dir: Path | None = None,
) -> dict[str, Any]:
    """Capture a note, URL, or local file into ``raw/<id>.json``.

    Deduplicates against existing captures by whitespace-normalized SHA-256
    content hash unless *force* is ``True``.
    """
    detected_type = detect_source_type(target, explicit_type=source_type)
    capture_id = generate_capture_id()
    created_at = utc_now_iso()

    target_raw_dir = config.RAW_DIR if raw_dir is None else raw_dir
    target_assets_dir = config.RAW_ASSETS_DIR if assets_dir is None else assets_dir
    target_raw_dir.mkdir(parents=True, exist_ok=True)

    copied_asset_path: Path | None = None
    if detected_type == "note":
        extracted = extract_note(target)
        origin = source_origin
    elif detected_type == "link":
        extracted = extract_link(target)
        origin = str(extracted["raw_content"])
    else:
        src_file = Path(target.strip())
        extracted = extract_file(
            src_file, capture_id=capture_id, assets_dir=target_assets_dir
        )
        origin = _resolve_file_origin(src_file)
        candidate_dest = target_assets_dir / f"{capture_id}_{sanitize_filename(src_file.name)}"
        if candidate_dest.exists() and src_file.resolve() != candidate_dest.resolve():
            copied_asset_path = candidate_dest

    content_hash = compute_content_hash(extracted["extracted_text"])

    if not force:
        dup_path = is_duplicate(content_hash, raw_dir=target_raw_dir)
        if dup_path is not None:
            if copied_asset_path is not None:
                copied_asset_path.unlink(missing_ok=True)
            existing_record = json.loads(dup_path.read_text(encoding="utf-8"))
            logger.info(
                "Duplicate capture detected (existing id=%s); skipping write.",
                existing_record.get("id"),
            )
            result = dict(existing_record)
            result["duplicate"] = True
            return result

    title_hint = (
        title.strip()
        if title and title.strip()
        else str(extracted["title_hint"])
    )

    record: dict[str, Any] = {
        "id": capture_id,
        "created_at": created_at,
        "source_type": detected_type,
        "source_origin": origin,
        "title_hint": title_hint,
        "raw_content": extracted["raw_content"],
        "extracted_text": extracted["extracted_text"],
        "asset_path": extracted["asset_path"],
        "content_hash": content_hash,
        "pipeline_state": {
            "classified": False,
            "wiki_path": None,
            "last_error": extracted["last_error"],
        },
    }

    out_path = target_raw_dir / f"{capture_id}.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(out_path)
    logger.info("Saved %s capture %s -> %s", detected_type, capture_id, out_path)

    result = dict(record)
    result["duplicate"] = False
    return result


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``capture.py``."""
    parser = argparse.ArgumentParser(
        description="Capture a note, web URL, or local file into SecondSelf raw/."
    )
    parser.add_argument(
        "target",
        help="Note text, http/https URL, or local file path to capture.",
    )
    parser.add_argument(
        "--type",
        dest="source_type",
        choices=("note", "link", "file"),
        default=None,
        help="Explicitly override auto-detected input type.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional title hint overriding auto-extracted title.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Persist capture even if an identical content_hash already exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for capturing items into ``raw/``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        result = capture(
            target=args.target,
            source_type=args.source_type,
            title=args.title,
            force=args.force,
            source_origin="cli",
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if result.get("duplicate"):
        print(
            f"Duplicate skipped: matches existing capture {result['id']} "
            f"(use --force to save anyway)."
        )
    else:
        print(
            f"Captured [{result['source_type']}] {result['id']}: "
            f"{result['title_hint']}"
        )
        if result["pipeline_state"].get("last_error"):
            print(
                f"Warning: {result['pipeline_state']['last_error']}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
