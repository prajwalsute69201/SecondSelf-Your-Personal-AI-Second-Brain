"""Shared YAML-frontmatter Markdown utilities for SecondSelf wiki notes.

Provides safe frontmatter parsing and atomic Markdown serialization used across
``classify.py``, ``link.py``, ``build_graph.py``, and ``ask.py``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

# Canonical YAML frontmatter key order from DOCS/CONVENTIONS.MD Section 3.2.
FRONTMATTER_KEY_ORDER: tuple[str, ...] = (
    "id",
    "title",
    "category",
    "tags",
    "summary",
    "source_type",
    "source_origin",
    "created_at",
    "updated_at",
    "links",
)

# Match only a leading YAML frontmatter block so '---' horizontal rules in the
# body never split the document (EDGECASES.MD CLS-05).
_FRONTMATTER_RE = re.compile(
    r"^\ufeff?---\r?\n(.*?)\r?\n---(?:\r?\n(.*))?\Z",
    re.DOTALL,
)


def _order_frontmatter(frontmatter: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of *frontmatter* ordered per CONVENTIONS.MD."""
    ordered: dict[str, Any] = {}
    for key in FRONTMATTER_KEY_ORDER:
        if key in frontmatter:
            ordered[key] = frontmatter[key]
    for key, value in frontmatter.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def parse_wiki_note(path: Path) -> tuple[dict[str, Any], str]:
    """Parse a wiki Markdown file into ``(frontmatter_dict, body_markdown)``.

    Only the leading YAML ``---`` block is parsed via ``yaml.safe_load`` so
    horizontal rules (``---``) inside the body remain intact.
    """
    note_path = Path(path)
    raw_text = note_path.read_text(encoding="utf-8")

    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text

    yaml_block = match.group(1)
    body = match.group(2) or ""
    body = body.replace("\r\n", "\n").replace("\r", "\n").lstrip("\n")

    parsed = yaml.safe_load(yaml_block)
    if parsed is None:
        return {}, body
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Expected YAML mapping in frontmatter of {note_path}, got {type(parsed).__name__}"
        )
    return parsed, body


def write_wiki_note(
    path: Path,
    frontmatter: dict[str, Any],
    body: str,
) -> None:
    """Serialize *frontmatter* and *body* atomically to a UTF-8 Markdown file."""
    note_path = Path(path)
    note_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = _order_frontmatter(frontmatter)
    yaml_text = yaml.safe_dump(
        ordered,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )

    clean_body = body.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if clean_body:
        content = f"---\n{yaml_text}---\n\n{clean_body}\n"
    else:
        content = f"---\n{yaml_text}---\n"

    tmp_path = note_path.with_suffix(f"{note_path.suffix}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(note_path)
