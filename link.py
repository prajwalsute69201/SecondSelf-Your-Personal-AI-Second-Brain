"""Embeddings index and semantic auto-linking engine for SecondSelf.

Maintains an incremental L2-normalized ``float32`` vector index under
``.cache/`` using ``sentence-transformers`` and creates bidirectional semantic
links between related PARA wiki notes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

import config
from wiki_utils import parse_wiki_note, write_wiki_note

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIM: int = 384
EMBEDDING_BODY_MAX_CHARS: int = 2000
EMBEDDING_BATCH_SIZE: int = 32

_RELATED_SECTION_RE = re.compile(
    r"(?:^|\n)##\s+Related Notes\b.*\Z",
    re.DOTALL | re.IGNORECASE,
)


def _compute_text_hash(text: str) -> str:
    """Return ``sha256:<hex>`` for composed embedding input text."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _to_portable_wiki_path(path: Path) -> str:
    """Return a POSIX path relative to ``BASE_DIR`` when possible."""
    try:
        return path.resolve().relative_to(config.BASE_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load the configured ``SentenceTransformer`` model on CPU."""
    target_model = model_name or config.EMBEDDING_MODEL
    logger.info("Loading embedding model %s on CPU...", target_model)
    return SentenceTransformer(target_model, device="cpu")


def _strip_related_notes_section(body: str) -> str:
    """Remove trailing ``## Related Notes`` so auto-linking does not alter text hashes."""
    return _RELATED_SECTION_RE.sub("", body).strip()


def compose_embedding_text(meta: dict[str, Any], body: str) -> str:
    """Combine note metadata and leading body prose (up to 2,000 chars) for embedding."""
    title = str(meta.get("title") or "").strip()
    category = str(meta.get("category") or "").strip()
    raw_tags = meta.get("tags") or []
    if isinstance(raw_tags, list):
        tags_str = ", ".join(str(t).strip() for t in raw_tags if str(t).strip())
    else:
        tags_str = str(raw_tags).strip()
    summary = str(meta.get("summary") or "").strip()

    clean_body = _strip_related_notes_section(body)[:EMBEDDING_BODY_MAX_CHARS].strip()

    return (
        f"Title: {title}\n"
        f"Category: {category}\n"
        f"Tags: {tags_str}\n"
        f"Summary: {summary}\n\n"
        f"{clean_body}"
    ).strip()


def load_wiki_notes(wiki_dir: Path | None = None) -> list[dict[str, Any]]:
    """Scan ``wiki/**/*.md`` and return parsed note records sorted by path."""
    target_wiki_dir = config.WIKI_DIR if wiki_dir is None else wiki_dir
    if not target_wiki_dir.exists():
        return []

    notes: list[dict[str, Any]] = []
    for md_path in sorted(target_wiki_dir.rglob("*.md")):
        try:
            frontmatter, body = parse_wiki_note(md_path)
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable wiki note %s: %s", md_path, exc)
            continue

        note_id = str(frontmatter.get("id") or md_path.stem)
        notes.append(
            {
                "id": note_id,
                "meta": frontmatter,
                "body": body,
                "path": md_path,
                "wiki_path": _to_portable_wiki_path(md_path),
            }
        )
    return notes


def _load_valid_cache(
    embeddings_path: Path,
    meta_path: Path,
    expected_model: str,
) -> tuple[np.ndarray, dict[str, tuple[str, np.ndarray]]] | None:
    """Load and validate ``.cache/embeddings.npy`` + ``embeddings_meta.json``.

    Returns ``(embeddings_matrix, {note_id: (text_hash, vector)})`` if valid,
    or ``None`` when absent, corrupt, or mismatched (LNK-02).
    """
    if not embeddings_path.is_file() or not meta_path.is_file():
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.load(embeddings_path, allow_pickle=False)
    except Exception as exc:
        logger.warning("Corrupt embedding cache (%s); rebuilding.", exc)
        return None

    if not isinstance(meta, dict) or meta.get("model") != expected_model:
        logger.warning(
            "Embedding cache model mismatch (got %r, expected %r); rebuilding.",
            meta.get("model") if isinstance(meta, dict) else None,
            expected_model,
        )
        return None

    entries = meta.get("entries")
    dimension = meta.get("dimension", DEFAULT_EMBEDDING_DIM)
    if not isinstance(entries, list) or embeddings.ndim != 2:
        logger.warning("Invalid embedding cache shape/entries; rebuilding.")
        return None

    if embeddings.shape[0] != len(entries) or (
        embeddings.shape[0] > 0 and embeddings.shape[1] != dimension
    ):
        logger.warning(
            "Embedding cache shape mismatch (%s vs %d entries, dim=%s); rebuilding.",
            embeddings.shape,
            len(entries),
            dimension,
        )
        return None

    embeddings = np.asarray(embeddings, dtype=np.float32)
    cached_by_id: dict[str, tuple[str, np.ndarray]] = {}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return None
        note_id = entry.get("id")
        text_hash = entry.get("text_hash")
        if not isinstance(note_id, str) or not isinstance(text_hash, str):
            return None
        cached_by_id[note_id] = (text_hash, embeddings[idx])

    return embeddings, cached_by_id


def _persist_cache(
    embeddings: np.ndarray,
    entries: list[dict[str, Any]],
    embeddings_path: Path,
    meta_path: Path,
    model_name: str,
) -> None:
    """Atomically write ``embeddings.npy`` and ``embeddings_meta.json``."""
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    dimension = int(embeddings.shape[1]) if embeddings.ndim == 2 and embeddings.shape[1] > 0 else DEFAULT_EMBEDDING_DIM

    tmp_npy = embeddings_path.with_name(f"{embeddings_path.stem}.tmp.npy")
    with open(tmp_npy, "wb") as fh:
        np.save(fh, np.asarray(embeddings, dtype=np.float32))
    tmp_npy.replace(embeddings_path)

    payload = {
        "model": model_name,
        "dimension": dimension,
        "entries": entries,
    }
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_meta.replace(meta_path)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized ``float32`` vectors (guarding against zero norms)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


def sync_embeddings_index(
    notes: list[dict[str, Any]],
    model: SentenceTransformer | None = None,
    cache_dir: Path | None = None,
    rebuild_cache: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Synchronize ``.cache/embeddings.npy`` & ``embeddings_meta.json`` with *notes*.

    Only newly added or modified notes (detected via ``text_hash``) are encoded.
    Deleted notes are automatically pruned from the index (LNK-03).
    """
    target_cache_dir = config.CACHE_DIR if cache_dir is None else cache_dir
    embeddings_path = target_cache_dir / "embeddings.npy"
    meta_path = target_cache_dir / "embeddings_meta.json"
    expected_model = config.EMBEDDING_MODEL

    if not notes:
        empty_matrix = np.empty((0, DEFAULT_EMBEDDING_DIM), dtype=np.float32)
        _persist_cache(empty_matrix, [], embeddings_path, meta_path, expected_model)
        return empty_matrix, []

    cached_by_id: dict[str, tuple[str, np.ndarray]] = {}
    if not rebuild_cache:
        loaded = _load_valid_cache(embeddings_path, meta_path, expected_model)
        if loaded is not None:
            _, cached_by_id = loaded

    composed_records: list[tuple[str, str, str, str]] = []
    vectors_by_pos: list[np.ndarray | None] = [None] * len(notes)
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for idx, note in enumerate(notes):
        meta = note.get("meta") if isinstance(note.get("meta"), dict) else note
        body = str(note.get("body") or "")
        note_id = str(note.get("id") or meta.get("id") or f"note-{idx}")
        wiki_path = str(note.get("wiki_path") or "")

        composed = compose_embedding_text(meta, body)
        text_hash = _compute_text_hash(composed)
        composed_records.append((note_id, wiki_path, text_hash, composed))

        cached = cached_by_id.get(note_id)
        if cached is not None and cached[0] == text_hash:
            vectors_by_pos[idx] = cached[1]
        else:
            missing_indices.append(idx)
            missing_texts.append(composed)

    if missing_texts:
        active_model = model if model is not None else get_embedding_model()
        encoded = active_model.encode(
            missing_texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        encoded_norm = _normalize_rows(encoded)
        for pos, vec in zip(missing_indices, encoded_norm):
            vectors_by_pos[pos] = vec

    matrix = np.vstack([vec for vec in vectors_by_pos if vec is not None]).astype(
        np.float32
    )
    entries: list[dict[str, Any]] = [
        {
            "row": idx,
            "id": note_id,
            "wiki_path": wiki_path,
            "text_hash": text_hash,
        }
        for idx, (note_id, wiki_path, text_hash, _) in enumerate(composed_records)
    ]

    _persist_cache(matrix, entries, embeddings_path, meta_path, expected_model)
    logger.info(
        "Embedding index synced: %d total notes (%d encoded, %d cached).",
        len(entries),
        len(missing_texts),
        len(entries) - len(missing_texts),
    )
    return matrix, entries


def compute_symmetric_links(
    notes: list[dict[str, Any]],
    embeddings: np.ndarray,
    threshold: float,
    max_links: int,
) -> dict[int, list[dict[str, Any]]]:
    """Compute top-K cosine neighbors >= *threshold* and symmetrize A <-> B."""
    count = len(notes)
    links_by_idx: dict[int, list[dict[str, Any]]] = {i: [] for i in range(count)}
    if count <= 1:
        return links_by_idx

    sim_matrix = np.asarray(embeddings @ embeddings.T, dtype=np.float32)
    np.fill_diagonal(sim_matrix, -1.0)

    undirected_edges: dict[tuple[int, int], float] = {}
    for i in range(count):
        row_scores = sim_matrix[i]
        candidates = [
            (float(row_scores[j]), j)
            for j in range(count)
            if j != i and float(row_scores[j]) >= threshold
        ]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        for raw_score, j in candidates[:max_links]:
            edge_key = (min(i, j), max(i, j))
            rounded = round(raw_score, 3)
            if edge_key not in undirected_edges or rounded > undirected_edges[edge_key]:
                undirected_edges[edge_key] = rounded

    for (i, j), score in undirected_edges.items():
        meta_i = notes[i].get("meta") or {}
        meta_j = notes[j].get("meta") or {}
        title_i = str(meta_i.get("title") or notes[i]["id"]).strip()
        title_j = str(meta_j.get("title") or notes[j]["id"]).strip()

        links_by_idx[i].append(
            {
                "target_id": str(notes[j]["id"]),
                "target_title": title_j,
                "score": score,
            }
        )
        links_by_idx[j].append(
            {
                "target_id": str(notes[i]["id"]),
                "target_title": title_i,
                "score": score,
            }
        )

    for idx in links_by_idx:
        links_by_idx[idx].sort(key=lambda item: (-float(item["score"]), item["target_id"]))

    return links_by_idx


def _render_related_notes_section(links: list[dict[str, Any]]) -> str:
    """Render the ``## Related Notes`` Markdown footer block."""
    if not links:
        return "## Related Notes"

    lines = ["## Related Notes"]
    for item in links:
        target_title = str(item["target_title"]).strip()
        target_id = str(item["target_id"]).strip()
        score = float(item["score"])
        lines.append(f"- [[{target_title}]] (`{target_id}`, similarity: `{score:.2f}`)")
    return "\n".join(lines)


def _update_body_related_notes(body: str, links: list[dict[str, Any]]) -> str:
    """Replace only ``## Related Notes`` to EOF, keeping ``## Content`` untouched."""
    related_section = _render_related_notes_section(links)
    normalized_body = body.replace("\r\n", "\n").replace("\r", "\n")

    if _RELATED_SECTION_RE.search(normalized_body):
        prefix = _RELATED_SECTION_RE.sub("", normalized_body).rstrip("\n")
        if prefix:
            return f"{prefix}\n\n{related_section}"
        return related_section

    stripped = normalized_body.rstrip("\n")
    if stripped:
        return f"{stripped}\n\n{related_section}"
    return related_section


def link_notes(
    threshold: float | None = None,
    max_links: int | None = None,
    rebuild_cache: bool = False,
    wiki_dir: Path | None = None,
    cache_dir: Path | None = None,
    model: SentenceTransformer | None = None,
) -> dict[str, Any]:
    """Embed wiki notes and write bidirectional semantic links idempotently."""
    eff_threshold = (
        config.SIMILARITY_THRESHOLD
        if threshold is None
        else min(max(float(threshold), 0.0), 1.0)
    )
    eff_max_links = (
        config.MAX_LINKS_PER_NOTE
        if max_links is None
        else max(int(max_links), 1)
    )

    notes = load_wiki_notes(wiki_dir=wiki_dir)
    if not notes:
        sync_embeddings_index([], model=model, cache_dir=cache_dir, rebuild_cache=rebuild_cache)
        logger.info("No wiki notes found; skipping auto-linking.")
        return {
            "notes": 0,
            "edges": 0,
            "updated_files": 0,
            "threshold": eff_threshold,
            "max_links": eff_max_links,
        }

    embeddings, _ = sync_embeddings_index(
        notes,
        model=model,
        cache_dir=cache_dir,
        rebuild_cache=rebuild_cache,
    )
    links_by_idx = compute_symmetric_links(
        notes,
        embeddings,
        threshold=eff_threshold,
        max_links=eff_max_links,
    )

    updated_files = 0
    now_iso = datetime.now(timezone.utc).isoformat()
    for idx, note in enumerate(notes):
        frontmatter = dict(note.get("meta") or {})
        old_body = str(note.get("body") or "")
        old_links = frontmatter.get("links") or []
        new_links = links_by_idx[idx]
        new_body = _update_body_related_notes(old_body, new_links)

        links_changed = old_links != new_links
        body_changed = old_body.strip("\n") != new_body.strip("\n")
        if not links_changed and not body_changed:
            continue

        frontmatter["links"] = new_links
        frontmatter["updated_at"] = now_iso
        write_wiki_note(Path(note["path"]), frontmatter, new_body)
        updated_files += 1

    edge_count = sum(len(v) for v in links_by_idx.values()) // 2
    logger.info(
        "Auto-linking complete: %d notes, %d undirected edges, %d files updated (threshold=%.2f, max_links=%d).",
        len(notes),
        edge_count,
        updated_files,
        eff_threshold,
        eff_max_links,
    )
    return {
        "notes": len(notes),
        "edges": edge_count,
        "updated_files": updated_files,
        "threshold": eff_threshold,
        "max_links": eff_max_links,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``link.py``."""
    parser = argparse.ArgumentParser(
        description="Compute embeddings and insert bidirectional semantic links in wiki/."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=f"Minimum cosine similarity to link notes (default: {config.SIMILARITY_THRESHOLD}).",
    )
    parser.add_argument(
        "--max-links",
        dest="max_links",
        type=int,
        default=None,
        help=f"Max top-K neighbors selected per note before symmetrization (default: {config.MAX_LINKS_PER_NOTE}).",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Force recomputation of all embeddings ignoring .cache/.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for semantic auto-linking."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        summary = link_notes(
            threshold=args.threshold,
            max_links=args.max_links,
            rebuild_cache=args.rebuild_cache,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(
        f"Linked {summary['notes']} notes -> {summary['edges']} bidirectional edges "
        f"({summary['updated_files']} files updated, threshold={summary['threshold']:.2f}, "
        f"max_links={summary['max_links']})."
    )


if __name__ == "__main__":
    main()
