"""Wiki parser and graph data builder for SecondSelf.

Scans ``wiki/**/*.md``, extracts node metadata and both semantic (frontmatter)
and explicit (``[[wikilink]]``) edges, and builds a canonical undirected graph
structure matching ``DOCS/ARCHITECTURE.MD`` Section 3.4.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import webbrowser
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from wiki_utils import parse_wiki_note

logger = logging.getLogger(__name__)

CONTENT_PREVIEW_CHARS: int = 500

_RELATED_SECTION_RE = re.compile(
    r"(?:^|\n)##\s+Related Notes\b.*\Z",
    re.DOTALL | re.IGNORECASE,
)
_WIKILINK_RE = re.compile(r"\[\[([^\[\]\r\n]+)\]\]")
_CONTENT_HEADING_RE = re.compile(r"^##\s+Content\s*\r?\n", re.MULTILINE)


def _to_portable_wiki_path(path: Path) -> str:
    """Return a POSIX path relative to ``BASE_DIR`` when possible."""
    try:
        return path.resolve().relative_to(config.BASE_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _infer_category(frontmatter: dict[str, Any], md_path: Path) -> str:
    """Resolve a valid PARA category from frontmatter or parent folder name."""
    raw_cat = str(frontmatter.get("category") or "").strip()
    if raw_cat in config.PARA_CATEGORIES:
        return raw_cat
    parent_name = md_path.parent.name
    if parent_name in config.PARA_CATEGORIES:
        return parent_name
    return "Resources"


def _extract_content_preview(body: str, max_chars: int = CONTENT_PREVIEW_CHARS) -> str:
    """Return a clean <=500-char excerpt from the note's ``## Content`` section."""
    body_without_related = _RELATED_SECTION_RE.sub("", body).strip()
    match = _CONTENT_HEADING_RE.search(body_without_related)
    excerpt_source = (
        body_without_related[match.end() :].strip()
        if match
        else body_without_related
    )
    collapsed = re.sub(r"\s+", " ", excerpt_source).strip()
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 3].rstrip() + "..."
    return collapsed


def _extract_manual_wikilinks(body: str) -> list[str]:
    """Extract ``[[Target]]`` references from the note body outside ``## Related Notes``."""
    user_body = _RELATED_SECTION_RE.sub("", body)
    targets: list[str] = []
    for raw_inner in _WIKILINK_RE.findall(user_body):
        # Support Obsidian-style [[Target Title|Display Alias]]
        target = raw_inner.split("|", 1)[0].strip()
        if target:
            targets.append(target)
    return targets


def _add_or_merge_edge(
    edge_map: dict[str, dict[str, Any]],
    src_id: str,
    dst_id: str,
    weight: float,
    edge_type: str,
) -> None:
    """Insert or update an undirected edge using canonical ID ``min__max`` (GRP-02)."""
    if src_id == dst_id:
        return

    canon_src, canon_dst = (src_id, dst_id) if src_id < dst_id else (dst_id, src_id)
    edge_id = f"{canon_src}__{canon_dst}"
    rounded_weight = round(float(weight), 3)

    existing = edge_map.get(edge_id)
    if existing is None:
        edge_map[edge_id] = {
            "id": edge_id,
            "source": canon_src,
            "target": canon_dst,
            "weight": rounded_weight,
            "type": edge_type,
        }
        return

    if rounded_weight > existing["weight"] or (
        rounded_weight == existing["weight"] and edge_type == "explicit"
    ):
        existing["weight"] = rounded_weight
        existing["type"] = edge_type


def _filter_graph(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    categories: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    min_weight: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply live PARA category, tag, and edge-weight filters."""
    filtered_nodes = nodes
    if categories is not None:
        allowed_cats = {str(c).strip() for c in categories}
        filtered_nodes = [n for n in filtered_nodes if n["category"] in allowed_cats]

    if tags is not None:
        tag_list = [str(t).strip().lower() for t in tags if str(t).strip()]
        if tag_list:
            allowed_tags = set(tag_list)
            filtered_nodes = [
                n
                for n in filtered_nodes
                if any(t.lower() in allowed_tags for t in n.get("tags", []))
            ]

    active_ids = {n["id"] for n in filtered_nodes}
    threshold = float(min_weight) if min_weight is not None else None
    filtered_edges = [
        e
        for e in edges
        if e["source"] in active_ids
        and e["target"] in active_ids
        and (threshold is None or float(e["weight"]) >= threshold)
    ]
    return filtered_nodes, filtered_edges


def build_graph(
    wiki_dir: Path | None = None,
    categories: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    min_weight: float | None = None,
) -> dict[str, Any]:
    """Parse ``wiki/**/*.md`` and construct the graph payload (with optional filters).

    Args:
        wiki_dir: Root wiki directory (defaults to ``config.WIKI_DIR``).
        categories: Optional collection of PARA categories to retain. Passing
            ``None`` includes all categories; passing an empty collection keeps
            zero nodes.
        tags: Optional collection of tags to filter by (OR match). ``None`` or
            empty collection disables tag filtering.
        min_weight: Optional minimum edge weight threshold.
    """
    target_wiki_dir = config.WIKI_DIR if wiki_dir is None else wiki_dir

    nodes: list[dict[str, Any]] = []
    parsed_records: list[tuple[dict[str, Any], str, Path]] = []
    node_ids: set[str] = set()
    title_lookup: dict[str, str] = {}
    stem_lookup: dict[str, str] = {}

    if target_wiki_dir.exists():
        for md_path in sorted(target_wiki_dir.rglob("*.md")):
            try:
                frontmatter, body = parse_wiki_note(md_path)
            except (OSError, ValueError) as exc:
                logger.warning("Skipping unreadable wiki note %s: %s", md_path, exc)
                continue

            node_id = str(frontmatter.get("id") or md_path.stem).strip()
            if node_id in node_ids:
                logger.warning("Duplicate node ID %s at %s; skipping.", node_id, md_path)
                continue

            label = str(frontmatter.get("title") or md_path.stem).strip()
            category = _infer_category(frontmatter, md_path)
            raw_tags = frontmatter.get("tags") or []
            node_tags = [str(t).strip() for t in raw_tags if str(t).strip()] if isinstance(raw_tags, list) else []

            node: dict[str, Any] = {
                "id": node_id,
                "label": label,
                "category": category,
                "tags": node_tags,
                "summary": str(frontmatter.get("summary") or "").strip(),
                "content_preview": _extract_content_preview(body),
                "full_content": body.strip(),
                "source_type": str(frontmatter.get("source_type") or "note").strip(),
                "source_origin": str(frontmatter.get("source_origin") or "").strip(),
                "created_at": str(frontmatter.get("created_at") or "").strip(),
                "degree": 0,
                "wiki_path": _to_portable_wiki_path(md_path),
            }
            nodes.append(node)
            parsed_records.append((frontmatter, body, md_path))
            node_ids.add(node_id)
            title_lookup.setdefault(label.lower(), node_id)
            stem_lookup.setdefault(md_path.stem.lower(), node_id)

    edge_map: dict[str, dict[str, Any]] = {}
    for frontmatter, body, md_path in parsed_records:
        src_id = str(frontmatter.get("id") or md_path.stem).strip()

        # 1. Semantic links from YAML frontmatter
        raw_links = frontmatter.get("links") or []
        if isinstance(raw_links, list):
            for item in raw_links:
                if not isinstance(item, dict):
                    continue
                target_id = str(item.get("target_id") or "").strip()
                if not target_id:
                    continue
                if target_id not in node_ids:
                    logger.warning(
                        "Skipping dangling semantic link %s -> %s in %s.",
                        src_id,
                        target_id,
                        md_path,
                    )
                    continue
                score = item.get("score", 0.0)
                try:
                    weight = float(score)
                except (TypeError, ValueError):
                    weight = 0.0
                _add_or_merge_edge(edge_map, src_id, target_id, weight, "semantic")

        # 2. Explicit [[Title]] wikilinks found in the body outside ## Related Notes
        for target_ref in _extract_manual_wikilinks(body):
            key = target_ref.lower()
            target_id = (
                target_ref
                if target_ref in node_ids
                else title_lookup.get(key) or stem_lookup.get(key)
            )
            if not target_id or target_id not in node_ids:
                logger.warning(
                    "Skipping dangling wikilink [[%s]] in %s.",
                    target_ref,
                    md_path,
                )
                continue
            _add_or_merge_edge(edge_map, src_id, target_id, 1.0, "explicit")

    nodes.sort(key=lambda n: n["id"])
    edges = sorted(edge_map.values(), key=lambda e: e["id"])
    return filter_graph_data(
        {
            "metadata": {"generated_at": datetime.now(timezone.utc).isoformat()},
            "nodes": nodes,
            "edges": edges,
        },
        categories=categories,
        tags=tags,
        min_weight=min_weight,
    )


def filter_graph_data(
    graph_data: dict[str, Any],
    categories: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    min_weight: float | None = None,
) -> dict[str, Any]:
    """Return a filtered copy of *graph_data* with recomputed degrees and metadata."""
    raw_nodes = [dict(n) for n in (graph_data.get("nodes") or [])]
    raw_edges = [dict(e) for e in (graph_data.get("edges") or [])]

    nodes, edges = _filter_graph(
        raw_nodes,
        raw_edges,
        categories=categories,
        tags=tags,
        min_weight=min_weight,
    )

    degree_by_id: dict[str, int] = {node["id"]: 0 for node in nodes}
    for edge in edges:
        degree_by_id[edge["source"]] += 1
        degree_by_id[edge["target"]] += 1

    category_counts: dict[str, int] = {cat: 0 for cat in config.PARA_CATEGORIES}
    for node in nodes:
        node["degree"] = degree_by_id[node["id"]]
        cat = node.get("category", "Resources")
        if cat in category_counts:
            category_counts[cat] += 1

    generated_at = (
        (graph_data.get("metadata") or {}).get("generated_at")
        or datetime.now(timezone.utc).isoformat()
    )
    return {
        "metadata": {
            "generated_at": generated_at,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "categories": category_counts,
        },
        "nodes": nodes,
        "edges": edges,
    }


def export_graph(
    output_path: Path | None = None,
    wiki_dir: Path | None = None,
    categories: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    min_weight: float | None = None,
) -> dict[str, Any]:
    """Build the wiki graph and write deterministic JSON to *output_path*."""
    target_output = config.GRAPH_PATH if output_path is None else Path(output_path)
    target_output.parent.mkdir(parents=True, exist_ok=True)

    graph_data = build_graph(
        wiki_dir=wiki_dir,
        categories=categories,
        tags=tags,
        min_weight=min_weight,
    )

    tmp_path = target_output.with_suffix(f"{target_output.suffix}.tmp")
    tmp_path.write_text(
        json.dumps(graph_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(target_output)
    logger.info(
        "Exported graph (%d nodes, %d edges) -> %s",
        graph_data["metadata"]["node_count"],
        graph_data["metadata"]["edge_count"],
        target_output,
    )
    return graph_data


def export_graph_html(
    graph_data: dict[str, Any],
    html_path: Path,
    height_px: int = 720,
) -> Path:
    """Render *graph_data* as a standalone interactive HTML preview file."""
    from graph_component import render_graph_html

    target_html = Path(html_path)
    target_html.parent.mkdir(parents=True, exist_ok=True)
    html_content = render_graph_html(graph_data, height_px=height_px)

    tmp_path = target_html.with_suffix(f"{target_html.suffix}.tmp")
    tmp_path.write_text(html_content, encoding="utf-8")
    tmp_path.replace(target_html)
    logger.info("Exported interactive HTML graph -> %s", target_html)
    return target_html


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``build_graph.py``."""
    parser = argparse.ArgumentParser(
        description="Build nodes and edges from wiki/ and export graph.json."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.GRAPH_PATH,
        help=f"Output JSON file path (default: {config.GRAPH_PATH.name}).",
    )
    parser.add_argument(
        "--html",
        type=Path,
        default=None,
        help="Optional path to write a standalone vis-network HTML preview (e.g. preview.html).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Generate HTML preview and open it in the default web browser.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for exporting ``graph.json`` and optional HTML preview."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        graph_data = export_graph(output_path=args.output)
        html_out: Path | None = None
        if args.html is not None or args.preview:
            target_html = (
                args.html
                if args.html is not None
                else config.CACHE_DIR / "preview.html"
            )
            html_out = export_graph_html(graph_data, target_html)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    meta = graph_data["metadata"]
    print(
        f"Exported graph ({meta['node_count']} nodes, {meta['edge_count']} edges) "
        f"-> {args.output}"
    )
    if html_out is not None:
        print(f"Rendered interactive graph preview -> {html_out}")
        if args.preview:
            webbrowser.open(html_out.resolve().as_uri())


if __name__ == "__main__":
    main()
