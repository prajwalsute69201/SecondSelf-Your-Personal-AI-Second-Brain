"""Interactive Living Brain force-directed graph HTML renderer for SecondSelf.

Generates a self-contained ``vis-network`` HTML/CSS/JS document from
``graph.json`` payloads so it renders identically both in standalone browser
previews (Week 3) and inside Streamlit via ``st.components.v1.html`` (Week 4).
"""

from __future__ import annotations

import html
import json
from typing import Any

import config

VIS_NETWORK_CDN_URL: str = (
    "https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"
)
MAX_NODE_LABEL_CHARS: int = 32
MAX_TOOLTIP_EXCERPT_CHARS: int = 250


def _truncate_label(title: str, max_chars: int = MAX_NODE_LABEL_CHARS) -> str:
    """Truncate long on-canvas node labels while preserving full titles elsewhere (GRP-04)."""
    clean = " ".join(title.split()).strip()
    if len(clean) <= max_chars:
        return clean or "Untitled"
    return clean[: max_chars - 1].rstrip() + "…"


def _safe_json_for_script(payload: Any) -> str:
    """Serialize *payload* safely for embedding inside an HTML ``<script>`` tag (GRP-03)."""
    dumped = json.dumps(payload, ensure_ascii=False)
    return (
        dumped.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("</", "<\\/")
    )


def _prepare_vis_payload(graph_data: dict[str, Any]) -> dict[str, Any]:
    """Transform ``graph.json`` nodes and edges into ``vis-network`` datasets."""
    raw_nodes = graph_data.get("nodes") or []
    raw_edges = graph_data.get("edges") or []

    vis_nodes: list[dict[str, Any]] = []
    for node in raw_nodes:
        node_id = str(node.get("id") or "")
        full_title = str(node.get("label") or node_id)
        category = str(node.get("category") or "Resources")
        color = config.PARA_COLORS.get(category, config.PARA_COLORS["Resources"])
        degree = int(node.get("degree") or 0)
        size = 14 + min(degree * 4, 24)
        preview = str(node.get("content_preview") or "")
        if len(preview) > MAX_TOOLTIP_EXCERPT_CHARS:
            preview = preview[: MAX_TOOLTIP_EXCERPT_CHARS - 3].rstrip() + "..."

        vis_nodes.append(
            {
                "id": node_id,
                "label": _truncate_label(full_title),
                "fullTitle": full_title,
                "category": category,
                "tags": list(node.get("tags") or []),
                "summary": str(node.get("summary") or ""),
                "excerpt": preview,
                "fullContent": str(node.get("full_content") or ""),
                "sourceType": str(node.get("source_type") or "note"),
                "sourceOrigin": str(node.get("source_origin") or ""),
                "createdAt": str(node.get("created_at") or ""),
                "wikiPath": str(node.get("wiki_path") or ""),
                "degree": degree,
                "size": size,
                "shape": "dot",
                "color": {
                    "background": color,
                    "border": "#E2E8F0",
                    "highlight": {"background": color, "border": "#FFFFFF"},
                    "hover": {"background": color, "border": "#FFFFFF"},
                },
                "baseColor": color,
                "font": {
                    "color": "#E2E8F0",
                    "size": 13,
                    "face": "Inter, system-ui, -apple-system, sans-serif",
                    "strokeWidth": 3,
                    "strokeColor": "#0F172A",
                },
            }
        )

    vis_edges: list[dict[str, Any]] = []
    for edge in raw_edges:
        weight = float(edge.get("weight") or 0.0)
        edge_type = str(edge.get("type") or "semantic")
        clamped_weight = min(max(weight, 0.0), 1.0)
        if edge_type == "explicit":
            alpha = 0.78
            width = 2.4
            color_rgba = f"rgba(248, 250, 252, {alpha:.2f})"
        else:
            alpha = 0.22 + clamped_weight * 0.55
            width = 1.0 + clamped_weight * 2.5
            color_rgba = f"rgba(148, 163, 184, {alpha:.2f})"

        vis_edges.append(
            {
                "id": str(edge.get("id") or f"{edge.get('source')}__{edge.get('target')}"),
                "from": str(edge.get("source") or ""),
                "to": str(edge.get("target") or ""),
                "weight": round(clamped_weight, 3),
                "edgeType": edge_type,
                "width": round(width, 2),
                "dashes": edge_type == "explicit",
                "color": {
                    "color": color_rgba,
                    "highlight": "#F8FAFC",
                    "hover": "#CBD5E1",
                },
                "smooth": {"type": "continuous", "roundness": 0.2},
            }
        )

    return {
        "nodes": vis_nodes,
        "edges": vis_edges,
        "colors": config.PARA_COLORS,
    }


def _render_empty_html(height_px: int, message: str) -> str:
    """Render a dark-slate empty state when the graph contains zero nodes (GRP-05)."""
    safe_msg = html.escape(message)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0; padding: 0; width: 100%; height: {int(height_px)}px;
    background: #0F172A; color: #94A3B8;
    font-family: Inter, system-ui, -apple-system, sans-serif;
    display: flex; align-items: center; justify-content: center;
  }}
  .empty-box {{
    text-align: center; padding: 28px 36px; border-radius: 14px;
    background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2);
  }}
  .empty-title {{ color: #F1F5F9; font-size: 16px; font-weight: 600; margin-bottom: 6px; }}
  .empty-sub {{ font-size: 13px; color: #94A3B8; }}
</style>
</head>
<body>
  <div class="empty-box">
    <div class="empty-title">No notes to display</div>
    <div class="empty-sub">{safe_msg}</div>
  </div>
</body>
</html>
"""


def render_graph_html(graph_data: dict[str, Any], height_px: int = 680) -> str:
    """Render an interactive, pulsing ``vis-network`` HTML component for *graph_data*."""
    nodes = graph_data.get("nodes") or []
    if not nodes:
        return _render_empty_html(
            height_px,
            "No notes match the active filters or wiki/ is currently empty.",
        )

    payload = _prepare_vis_payload(graph_data)
    payload_json = _safe_json_for_script(payload)
    height = max(int(height_px), 320)

    legend_items = "".join(
        f'<span class="legend-item">'
        f'<span class="legend-dot" style="background:{html.escape(color)}"></span>'
        f'{html.escape(cat)}</span>'
        for cat, color in config.PARA_COLORS.items()
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SecondSelf — Living Brain</title>
<script src="{VIS_NETWORK_CDN_URL}"></script>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: {height}px;
    overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #162238 0%, #0F172A 72%);
    color: #F1F5F9;
    font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  #app-shell {{
    position: relative;
    width: 100%;
    height: 100%;
  }}
  #brain-canvas {{
    width: 100%;
    height: 100%;
  }}
  .toolbar {{
    position: absolute;
    top: 12px;
    left: 12px;
    right: 12px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    pointer-events: none;
    z-index: 20;
  }}
  .toolbar-group {{
    display: flex;
    align-items: center;
    gap: 8px;
    pointer-events: auto;
    background: rgba(15, 23, 42, 0.84);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 10px;
    padding: 6px 10px;
  }}
  .search-input {{
    background: rgba(30, 41, 59, 0.9);
    color: #F1F5F9;
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 13px;
    width: 220px;
    outline: none;
  }}
  .search-input:focus {{
    border-color: #7C83FD;
  }}
  .btn {{
    background: rgba(51, 65, 85, 0.85);
    color: #F1F5F9;
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s ease;
  }}
  .btn:hover {{
    background: rgba(124, 131, 253, 0.3);
    border-color: #7C83FD;
  }}
  .legend {{
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 12px;
    color: #CBD5E1;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .legend-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
  }}
  #hover-tooltip {{
    position: absolute;
    display: none;
    max-width: 340px;
    padding: 12px 14px;
    border-radius: 11px;
    background: rgba(15, 23, 42, 0.95);
    border: 1px solid rgba(148, 163, 184, 0.28);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.48);
    pointer-events: none;
    z-index: 30;
    font-size: 12px;
    line-height: 1.45;
  }}
  .tt-header {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 6px;
  }}
  .tt-title {{
    font-size: 13.5px;
    font-weight: 600;
    color: #F8FAFC;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 600;
    color: #0F172A;
    white-space: nowrap;
  }}
  .tags-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin-bottom: 7px;
  }}
  .tag-pill {{
    padding: 1px 6px;
    border-radius: 6px;
    background: rgba(124, 131, 253, 0.16);
    border: 1px solid rgba(124, 131, 253, 0.35);
    color: #C7D2FE;
    font-size: 10.5px;
  }}
  .tt-summary {{
    color: #E2E8F0;
    margin-bottom: 6px;
  }}
  .tt-excerpt {{
    color: #94A3B8;
    font-size: 11.5px;
    border-top: 1px solid rgba(148, 163, 184, 0.16);
    padding-top: 6px;
  }}
  #detail-drawer {{
    position: absolute;
    top: 60px;
    right: 12px;
    bottom: 12px;
    width: min(390px, calc(100% - 24px));
    display: none;
    flex-direction: column;
    background: rgba(15, 23, 42, 0.96);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 12px;
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.55);
    z-index: 35;
    overflow: hidden;
  }}
  .drawer-head {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 14px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    background: rgba(30, 41, 59, 0.65);
  }}
  .drawer-title {{
    font-size: 15px;
    font-weight: 600;
    color: #F8FAFC;
    margin: 0 0 6px 0;
  }}
  .drawer-close {{
    background: transparent;
    border: none;
    color: #94A3B8;
    font-size: 20px;
    line-height: 1;
    cursor: pointer;
    padding: 0 4px;
  }}
  .drawer-close:hover {{ color: #F8FAFC; }}
  .drawer-body {{
    padding: 12px 14px;
    overflow-y: auto;
    font-size: 12.5px;
    line-height: 1.55;
    color: #CBD5E1;
  }}
  .drawer-section-label {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #94A3B8;
    margin: 12px 0 5px 0;
  }}
  .neighbor-chip {{
    display: inline-block;
    margin: 2px 4px 2px 0;
    padding: 3px 8px;
    border-radius: 999px;
    font-size: 11.5px;
    background: rgba(30, 41, 59, 0.95);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #E2E8F0;
    cursor: pointer;
  }}
  .neighbor-chip:hover {{
    border-color: #7C83FD;
    color: #FFFFFF;
  }}
  .drawer-content-pre {{
    white-space: pre-wrap;
    word-break: break-word;
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 8px;
    padding: 10px;
    font-size: 12px;
    color: #E2E8F0;
  }}
  .fallback-error {{
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 24px;
    color: #FCA5A5;
  }}
</style>
</head>
<body>
<div id="app-shell">
  <div class="toolbar">
    <div class="toolbar-group">
      <input
        id="node-search"
        class="search-input"
        type="search"
        list="node-titles-list"
        placeholder="Search or focus a note..."
        aria-label="Search notes"
      />
      <datalist id="node-titles-list"></datalist>
      <button id="fit-btn" class="btn" type="button">Fit Graph</button>
    </div>
    <div class="toolbar-group legend">
      {legend_items}
    </div>
  </div>

  <div id="brain-canvas"></div>
  <div id="hover-tooltip" role="tooltip"></div>

  <aside id="detail-drawer" aria-label="Note Inspector">
    <div class="drawer-head">
      <div>
        <h3 id="drawer-title" class="drawer-title"></h3>
        <div id="drawer-meta"></div>
      </div>
      <button id="drawer-close" class="drawer-close" type="button" aria-label="Close">&times;</button>
    </div>
    <div id="drawer-body" class="drawer-body"></div>
  </aside>
</div>

<script>
(function() {{
  const GRAPH_DATA = {payload_json};
  const canvasEl = document.getElementById("brain-canvas");

  if (typeof vis === "undefined" || !vis.Network) {{
    canvasEl.innerHTML =
      '<div class="fallback-error"><div>' +
      '<strong>Unable to load vis-network library.</strong><br/>' +
      'Please check network connectivity to the CDN and reload.' +
      '</div></div>';
    return;
  }}

  function escapeHtml(value) {{
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }}

  function hexToRgba(hex, alpha) {{
    const clean = String(hex || "#7C83FD").replace("#", "");
    const full = clean.length === 3
      ? clean.split("").map((c) => c + c).join("")
      : clean.padEnd(6, "0").slice(0, 6);
    const num = parseInt(full, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return "rgba(" + r + "," + g + "," + b + "," + alpha.toFixed(3) + ")";
  }}

  function hashPhase(idStr) {{
    let h = 0;
    for (let i = 0; i < idStr.length; i++) {{
      h = (h * 31 + idStr.charCodeAt(i)) % 10007;
    }}
    return (h % 628) / 100.0;
  }}

  const nodeById = new Map();
  const phaseById = new Map();
  const datalistEl = document.getElementById("node-titles-list");

  GRAPH_DATA.nodes.forEach((n) => {{
    nodeById.set(n.id, n);
    phaseById.set(n.id, hashPhase(n.id));
    const opt = document.createElement("option");
    opt.value = n.fullTitle;
    datalistEl.appendChild(opt);
  }});

  const neighborsById = new Map();
  GRAPH_DATA.nodes.forEach((n) => neighborsById.set(n.id, []));
  GRAPH_DATA.edges.forEach((e) => {{
    if (neighborsById.has(e.from)) {{
      neighborsById.get(e.from).push({{ id: e.to, weight: e.weight, type: e.edgeType }});
    }}
    if (neighborsById.has(e.to)) {{
      neighborsById.get(e.to).push({{ id: e.from, weight: e.weight, type: e.edgeType }});
    }}
  }});

  const nodesDS = new vis.DataSet(GRAPH_DATA.nodes);
  const edgesDS = new vis.DataSet(GRAPH_DATA.edges);

  const options = {{
    nodes: {{
      borderWidth: 1.5,
      borderWidthSelected: 3,
      shadow: {{
        enabled: true,
        color: "rgba(0, 0, 0, 0.45)",
        size: 10,
        x: 0,
        y: 2
      }}
    }},
    edges: {{
      selectionWidth: 2
    }},
    physics: {{
      enabled: true,
      solver: "barnesHut",
      barnesHut: {{
        gravitationalConstant: -3500,
        centralGravity: 0.25,
        springLength: 140,
        springConstant: 0.04,
        damping: 0.09,
        avoidOverlap: 0.25
      }},
      stabilization: {{
        enabled: true,
        iterations: 160,
        updateInterval: 25
      }}
    }},
    interaction: {{
      hover: true,
      dragNodes: true,
      dragView: true,
      zoomView: true,
      tooltipDelay: 80
    }}
  }};

  const network = new vis.Network(canvasEl, {{ nodes: nodesDS, edges: edgesDS }}, options);

  let hoveredNodeId = null;
  let selectedNodeId = null;
  let pointerPos = {{ x: 0, y: 0 }};

  const tooltipEl = document.getElementById("hover-tooltip");
  const drawerEl = document.getElementById("detail-drawer");
  const drawerTitleEl = document.getElementById("drawer-title");
  const drawerMetaEl = document.getElementById("drawer-meta");
  const drawerBodyEl = document.getElementById("drawer-body");
  const searchInputEl = document.getElementById("node-search");

  canvasEl.addEventListener("mousemove", (evt) => {{
    const rect = canvasEl.getBoundingClientRect();
    pointerPos = {{ x: evt.clientX - rect.left, y: evt.clientY - rect.top }};
    if (tooltipEl.style.display === "block") {{
      positionTooltip();
    }}
  }});

  function positionTooltip() {{
    const shellRect = canvasEl.getBoundingClientRect();
    const ttRect = tooltipEl.getBoundingClientRect();
    let left = pointerPos.x + 16;
    let top = pointerPos.y + 16;
    if (left + ttRect.width > shellRect.width - 12) {{
      left = Math.max(12, pointerPos.x - ttRect.width - 16);
    }}
    if (top + ttRect.height > shellRect.height - 12) {{
      top = Math.max(12, pointerPos.y - ttRect.height - 16);
    }}
    tooltipEl.style.left = left + "px";
    tooltipEl.style.top = top + "px";
  }}

  function showTooltip(node) {{
    const badgeColor = node.baseColor || "#7C83FD";
    const tagsHtml = (node.tags || [])
      .map((t) => '<span class="tag-pill">#' + escapeHtml(t) + "</span>")
      .join("");
    const summaryHtml = node.summary
      ? '<div class="tt-summary">' + escapeHtml(node.summary) + "</div>"
      : "";
    const excerptHtml = node.excerpt
      ? '<div class="tt-excerpt">' + escapeHtml(node.excerpt) + "</div>"
      : "";

    tooltipEl.innerHTML =
      '<div class="tt-header">' +
        '<div class="tt-title">' + escapeHtml(node.fullTitle) + "</div>" +
        '<span class="badge" style="background:' + escapeHtml(badgeColor) + '">' +
          escapeHtml(node.category) +
        "</span>" +
      "</div>" +
      (tagsHtml ? '<div class="tags-row">' + tagsHtml + "</div>" : "") +
      summaryHtml +
      excerptHtml;

    tooltipEl.style.display = "block";
    positionTooltip();
  }}

  function hideTooltip() {{
    tooltipEl.style.display = "none";
  }}

  function openDrawer(nodeId) {{
    const node = nodeById.get(nodeId);
    if (!node) return;
    selectedNodeId = nodeId;
    drawerTitleEl.textContent = node.fullTitle;

    const badgeColor = node.baseColor || "#7C83FD";
    const tagsHtml = (node.tags || [])
      .map((t) => '<span class="tag-pill">#' + escapeHtml(t) + "</span>")
      .join("");
    drawerMetaEl.innerHTML =
      '<span class="badge" style="background:' + escapeHtml(badgeColor) + '">' +
        escapeHtml(node.category) +
      "</span> " +
      '<span style="font-size:11px;color:#94A3B8;margin-left:6px;">Degree: ' +
        escapeHtml(node.degree) +
      "</span>" +
      (tagsHtml ? '<div class="tags-row" style="margin-top:8px;margin-bottom:0;">' + tagsHtml + "</div>" : "");

    const neighbors = (neighborsById.get(nodeId) || [])
      .slice()
      .sort((a, b) => b.weight - a.weight);

    const neighborsHtml = neighbors.length
      ? neighbors
          .map((nb) => {{
            const target = nodeById.get(nb.id);
            const title = target ? target.fullTitle : nb.id;
            return (
              '<button class="neighbor-chip" type="button" data-node-id="' +
              escapeHtml(nb.id) + '">' +
              escapeHtml(title) + " (" + Number(nb.weight).toFixed(2) + ")" +
              "</button>"
            );
          }})
          .join("")
      : '<span style="color:#64748B;">No linked notes yet.</span>';

    const origin = node.sourceOrigin || "";
    const isHttp = /^https?:\\/\\//i.test(origin);
    const originHtml = origin
      ? (isHttp
          ? '<a href="' + escapeHtml(origin) + '" target="_blank" rel="noopener noreferrer" style="color:#93C5FD;">' + escapeHtml(origin) + "</a>"
          : escapeHtml(origin))
      : "Unknown";

    drawerBodyEl.innerHTML =
      (node.summary
        ? '<div class="drawer-section-label">Summary</div><div>' + escapeHtml(node.summary) + "</div>"
        : "") +
      '<div class="drawer-section-label">Source</div><div>' + originHtml + "</div>" +
      '<div class="drawer-section-label">Connected Notes (' + neighbors.length + ')</div>' +
      "<div>" + neighborsHtml + "</div>" +
      '<div class="drawer-section-label">Full Note</div>' +
      '<div class="drawer-content-pre">' + escapeHtml(node.fullContent || "") + "</div>";

    drawerBodyEl.querySelectorAll(".neighbor-chip").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        const targetId = btn.getAttribute("data-node-id");
        if (targetId) focusNode(targetId);
      }});
    }});

    drawerEl.style.display = "flex";
  }}

  function closeDrawer() {{
    selectedNodeId = null;
    drawerEl.style.display = "none";
  }}

  function focusNode(nodeId) {{
    if (!nodeById.has(nodeId)) return;
    network.selectNodes([nodeId]);
    network.focus(nodeId, {{
      scale: 1.25,
      animation: {{ duration: 450, easingFunction: "easeInOutQuad" }}
    }});
    openDrawer(nodeId);
  }}

  network.on("hoverNode", (params) => {{
    hoveredNodeId = params.node;
    const node = nodeById.get(params.node);
    if (node) showTooltip(node);
  }});

  network.on("blurNode", () => {{
    hoveredNodeId = null;
    hideTooltip();
  }});

  network.on("dragStart", () => {{
    hideTooltip();
  }});

  network.on("click", (params) => {{
    if (params.nodes && params.nodes.length > 0) {{
      openDrawer(params.nodes[0]);
    }} else {{
      closeDrawer();
    }}
  }});

  document.getElementById("drawer-close").addEventListener("click", closeDrawer);

  document.getElementById("fit-btn").addEventListener("click", () => {{
    network.fit({{ animation: {{ duration: 450, easingFunction: "easeInOutQuad" }} }});
  }});

  function handleSearch() {{
    const query = searchInputEl.value.trim().toLowerCase();
    if (!query) return;
    const exact = GRAPH_DATA.nodes.find((n) => n.fullTitle.toLowerCase() === query);
    const partial = exact || GRAPH_DATA.nodes.find((n) =>
      n.fullTitle.toLowerCase().includes(query) ||
      (n.tags || []).some((t) => t.toLowerCase().includes(query))
    );
    if (partial) {{
      focusNode(partial.id);
    }}
  }}

  searchInputEl.addEventListener("change", handleSearch);
  searchInputEl.addEventListener("keydown", (evt) => {{
    if (evt.key === "Enter") {{
      evt.preventDefault();
      handleSearch();
    }}
  }});

  // Living Brain pulsing halo animation around nodes
  let pulseTime = 0;
  network.on("beforeDrawing", (ctx) => {{
    const activeCenter = hoveredNodeId || selectedNodeId;
    const activeNeighbors = new Set();
    if (activeCenter && neighborsById.has(activeCenter)) {{
      neighborsById.get(activeCenter).forEach((nb) => activeNeighbors.add(nb.id));
    }}

    const positions = network.getPositions();
    for (const [id, pos] of Object.entries(positions)) {{
      const node = nodeById.get(id);
      if (!node) continue;
      const phase = phaseById.get(id) || 0;
      const wave = 0.5 + 0.5 * Math.sin(pulseTime * 2.1 + phase);
      const isFocused = id === activeCenter;
      const isNeighbor = activeNeighbors.has(id);

      const baseRadius = node.size || 16;
      const boost = isFocused ? 11 : isNeighbor ? 7 : 4;
      const outerRadius = baseRadius + 4 + wave * boost;
      const alpha = isFocused
        ? 0.28 + 0.22 * wave
        : isNeighbor
        ? 0.18 + 0.14 * wave
        : 0.08 + 0.10 * wave;

      ctx.save();
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, outerRadius, 0, Math.PI * 2);
      ctx.fillStyle = hexToRgba(node.baseColor, alpha);
      ctx.fill();

      if (isFocused || isNeighbor) {{
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, outerRadius + 5, 0, Math.PI * 2);
        ctx.strokeStyle = hexToRgba(node.baseColor, alpha * 0.85);
        ctx.lineWidth = isFocused ? 1.8 : 1.1;
        ctx.stroke();
      }}
      ctx.restore();
    }}
  }});

  function animatePulse(ts) {{
    pulseTime = ts * 0.001;
    network.redraw();
    window.requestAnimationFrame(animatePulse);
  }}
  window.requestAnimationFrame(animatePulse);
}})();
</script>
</body>
</html>
"""
