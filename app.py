"""Unified Streamlit application for SecondSelf — Personal AI Second Brain.

Combines live note/link/file ingestion, PARA wiki exploration, an interactive
vis-network Living Brain graph, and grounded RAG Q&A (``ask()``).
"""

from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
from typing import Any

import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer

import ask
import build_graph
import capture
import classify
import config
import graph_component
import link

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB upload cap (CAP-12)

st.set_page_config(
    page_title="SecondSelf — Living Brain",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Resource & Data Caching (Task 4.2.1)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Warming up SecondSelf embedding model...")
def get_embedding_model(model_name: str = config.EMBEDDING_MODEL) -> SentenceTransformer:
    """Load the local SentenceTransformer model once per server process (APP-03)."""
    return link.get_embedding_model(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_groq_client(api_key: str) -> Groq | None:
    """Return a cached Groq client when an API key is configured, else ``None`` (CFG-01)."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return None
    return Groq(api_key=clean_key)


@st.cache_data(ttl="1h", max_entries=8, show_spinner=False)
def load_graph_data() -> dict[str, Any]:
    """Load prebuilt ``graph.json`` or build it live from ``wiki/``."""
    if config.GRAPH_PATH.is_file():
        try:
            data = json.loads(config.GRAPH_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "nodes" in data and "edges" in data:
                return data
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read %s (%s); rebuilding from wiki/.", config.GRAPH_PATH, exc)
    return build_graph.build_graph()


@st.cache_data(ttl="1h", max_entries=8, show_spinner=False)
def load_wiki_index() -> list[dict[str, Any]]:
    """Load and parse all Markdown notes under ``wiki/``."""
    notes = link.load_wiki_notes()
    # Convert Path objects to strings so cached payloads remain cleanly serializable.
    serializable: list[dict[str, Any]] = []
    for note in notes:
        serializable.append(
            {
                "id": note["id"],
                "meta": note["meta"],
                "body": note["body"],
                "path": str(note["path"]),
                "wiki_path": note["wiki_path"],
            }
        )
    return serializable


@st.cache_data(ttl="1h", max_entries=8, show_spinner=False)
def load_raw_captures() -> list[dict[str, Any]]:
    """Load raw capture records from ``raw/*.json``, newest first."""
    if not config.RAW_DIR.exists():
        return []

    records: list[dict[str, Any]] = []
    for json_path in sorted(config.RAW_DIR.glob("*.json"), reverse=True):
        try:
            rec = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(rec, dict):
                records.append(rec)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable raw capture %s: %s", json_path, exc)
    return records


def clear_app_caches() -> None:
    """Invalidate all cached graph, wiki, and raw-capture data after mutations (APP-01)."""
    st.cache_data.clear()


def init_session_state() -> None:
    """Initialize required ``st.session_state`` keys in a single location."""
    defaults: dict[str, Any] = {
        "qa_history": [],
        "selected_node_id": None,
        "pipeline_busy": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# Bootstrap & Graceful Configuration Banner
# ---------------------------------------------------------------------------
init_session_state()

groq_api_key = config.get_groq_api_key()
groq_client = get_groq_client(groq_api_key)
graph_data = load_graph_data()
wiki_notes = load_wiki_index()

st.title(":material/psychology: SecondSelf — Living Brain")
st.caption("Local-first AI second brain: capture, organize with PARA, explore the graph, and ask anything.")

if groq_client is None:
    st.warning(
        "`GROQ_API_KEY` is not configured. Graph exploration and vector search remain available, "
        "while AI classification and Q&A synthesis require a Groq key in `.env` or `.streamlit/secrets.toml`.",
        icon=":material/key_off:",
    )


def run_full_pipeline(
    target: str,
    source_type: str,
    title: str | None = None,
    client: Groq | None = None,
) -> dict[str, Any]:
    """Execute capture -> classify -> link -> build_graph and refresh caches."""
    st.session_state.pipeline_busy = True
    completed = False
    outcome: dict[str, Any] = {"status": "failed", "capture": None}

    try:
        with st.status("Processing into SecondSelf...", expanded=True) as status:
            st.write(":material/inbox: Capturing raw input...")
            cap_record = capture.capture(
                target=target,
                source_type=source_type,
                title=title.strip() if title and title.strip() else None,
                source_origin="streamlit",
            )
            outcome["capture"] = cap_record

            if cap_record.get("duplicate") and (
                cap_record.get("pipeline_state") or {}
            ).get("classified"):
                clear_app_caches()
                status.update(
                    label=f"Already captured & filed ({cap_record['id']})",
                    state="complete",
                    expanded=False,
                )
                return {"status": "duplicate", "capture": cap_record}

            if client is None:
                clear_app_caches()
                status.update(
                    label="Captured raw note (GROQ_API_KEY required for AI filing)",
                    state="complete",
                    expanded=True,
                )
                st.warning(
                    "Saved raw capture, but skipped AI classification because `GROQ_API_KEY` is missing."
                )
                return {"status": "captured_only", "capture": cap_record}

            st.write(":material/category: Classifying into PARA...")
            raw_path = config.RAW_DIR / f"{cap_record['id']}.json"
            proc_result = classify.process_capture(
                raw_path,
                client=client,
                reprocess=True,
            )
            if proc_result["status"] == "failed":
                clear_app_caches()
                status.update(label="Classification failed", state="error", expanded=True)
                st.error(f"Classification failed: {proc_result['error']}")
                return {"status": "failed", "capture": cap_record, "error": proc_result["error"]}

            st.write(":material/hub: Updating embeddings & semantic links...")
            link.link_notes(model=get_embedding_model())

            st.write(":material/account_tree: Rebuilding graph.json...")
            build_graph.export_graph()

            clear_app_caches()
            status.update(
                label=f"Added to {proc_result['category']}: {cap_record['title_hint']}",
                state="complete",
                expanded=False,
            )
            completed = True
            outcome = {"status": "completed", "capture": cap_record, "classified": proc_result}
    except (ValueError, FileNotFoundError, OSError) as exc:
        st.error(f"Capture pipeline error: {exc}")
        return {"status": "failed", "capture": outcome.get("capture"), "error": str(exc)}
    except Exception as exc:
        logger.exception("Unexpected error during live capture pipeline")
        st.error(f"Unexpected pipeline error: {exc}")
        return {"status": "failed", "capture": outcome.get("capture"), "error": str(exc)}
    finally:
        st.session_state.pipeline_busy = False

    if completed:
        st.rerun()

    return outcome


def _save_temp_upload(uploaded_file: Any) -> Path:
    """Persist an uploaded Streamlit file safely to a temporary staging folder."""
    upload_dir = config.CACHE_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = capture.sanitize_filename(str(uploaded_file.name))
    dest = upload_dir / safe_name
    dest.write_bytes(uploaded_file.getvalue())
    return dest


# ---------------------------------------------------------------------------
# Sidebar: Quick Capture, Live Graph Filters, & Knowledge Metrics (Task 4.2.2)
# ---------------------------------------------------------------------------
all_nodes = graph_data.get("nodes") or []
all_tags = sorted(
    {
        str(tag).strip()
        for node in all_nodes
        for tag in (node.get("tags") or [])
        if str(tag).strip()
    }
)

with st.sidebar:
    st.subheader(":material/add_circle: Quick capture")
    capture_mode = (
        st.segmented_control(
            "Input mode",
            options=["Note", "Link", "File"],
            default="Note",
            key="capture_mode",
            label_visibility="collapsed",
        )
        or "Note"
    )
    capture_title = st.text_input(
        "Title (optional)",
        key="capture_title",
        placeholder="Auto-detected if left blank",
    )

    note_input = ""
    link_input = ""
    file_input = None
    if capture_mode == "Note":
        note_input = st.text_area(
            "Note text",
            key="capture_note_text",
            height=110,
            placeholder="Write a thought, snippet, or task...",
        )
    elif capture_mode == "Link":
        link_input = st.text_input(
            "Web URL",
            key="capture_link_url",
            placeholder="https://example.com/article",
        )
    else:
        file_input = st.file_uploader(
            "Upload file (max 10 MB)",
            type=["txt", "md", "markdown", "pdf", "png", "jpg", "jpeg"],
            key="capture_file_upload",
        )

    submit_capture = st.button(
        "Capture & process",
        type="primary",
        width="stretch",
        icon=":material/bolt:",
        disabled=st.session_state.pipeline_busy,
    )

    if submit_capture:
        if capture_mode == "Note":
            if not note_input.strip():
                st.warning("Please enter some note text before capturing.")
            else:
                run_full_pipeline(
                    target=note_input,
                    source_type="note",
                    title=capture_title,
                    client=groq_client,
                )
        elif capture_mode == "Link":
            if not link_input.strip():
                st.warning("Please enter a valid http/https URL.")
            else:
                run_full_pipeline(
                    target=link_input.strip(),
                    source_type="link",
                    title=capture_title,
                    client=groq_client,
                )
        else:
            if file_input is None:
                st.warning("Please choose a file to upload.")
            elif file_input.size > MAX_UPLOAD_BYTES:
                st.warning("File exceeds the 10 MB upload limit.")
            else:
                staged_path = _save_temp_upload(file_input)
                try:
                    run_full_pipeline(
                        target=str(staged_path),
                        source_type="file",
                        title=capture_title,
                        client=groq_client,
                    )
                finally:
                    staged_path.unlink(missing_ok=True)

    st.divider()
    st.subheader(":material/tune: Graph filters")
    selected_categories = st.multiselect(
        "PARA categories",
        options=list(config.PARA_CATEGORIES),
        default=list(config.PARA_CATEGORIES),
        key="filter_categories",
    )
    selected_tags = st.multiselect(
        "Filter by tags",
        options=all_tags,
        default=[],
        key="filter_tags",
    )
    min_weight = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(config.SIMILARITY_THRESHOLD),
        step=0.05,
        key="filter_min_weight",
    )

    filtered_graph = build_graph.filter_graph_data(
        graph_data,
        categories=selected_categories,
        tags=selected_tags,
        min_weight=min_weight,
    )
    filtered_nodes = filtered_graph.get("nodes") or []
    node_lookup = {n["id"]: n for n in filtered_nodes}
    focus_options = [""] + [n["id"] for n in filtered_nodes]
    selected_focus = st.selectbox(
        "Search / focus note",
        options=focus_options,
        format_func=lambda nid: (
            "All notes"
            if not nid
            else f"{node_lookup[nid]['label']} ({node_lookup[nid]['category']})"
        ),
        key="focus_node_selector",
    )
    st.session_state.selected_node_id = selected_focus or None

    st.divider()
    st.subheader(":material/analytics: Knowledge metrics")
    filtered_meta = filtered_graph.get("metadata") or {}
    cat_counts = filtered_meta.get("categories") or {}

    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Notes", int(filtered_meta.get("node_count", 0)))
    m_col2.metric("Links", int(filtered_meta.get("edge_count", 0)))

    c_col1, c_col2 = st.columns(2)
    c_col1.caption(f"Projects: **{int(cat_counts.get('Projects', 0))}**")
    c_col1.caption(f"Areas: **{int(cat_counts.get('Areas', 0))}**")
    c_col2.caption(f"Resources: **{int(cat_counts.get('Resources', 0))}**")
    c_col2.caption(f"Archives: **{int(cat_counts.get('Archives', 0))}**")


# ---------------------------------------------------------------------------
# Workspace Helpers & Callbacks (Task 4.2.3)
# ---------------------------------------------------------------------------
def _select_focus_node(node_id: str) -> None:
    """Sync selected node across sidebar and Note Inspector prior to rerun."""
    st.session_state.focus_node_selector = node_id
    st.session_state.selected_node_id = node_id or None


def _build_starter_prompts(notes: list[dict[str, Any]], limit: int = 4) -> list[str]:
    """Generate concise starter questions from the most frequent wiki tags."""
    tag_counts: Counter[str] = Counter()
    for note in notes:
        meta = note.get("meta") or {}
        for tag in meta.get("tags") or []:
            clean = str(tag).strip()
            if clean:
                tag_counts[clean] += 1

    if not tag_counts:
        return [
            "Summarize my recent notes",
            "What active projects am I tracking?",
            "What did I save about RAG or embeddings?",
        ]

    return [
        f"What did I save about {tag}?"
        for tag, _ in tag_counts.most_common(limit)
    ]


def _execute_oracle_query(
    question_text: str,
    client: Groq | None,
) -> None:
    """Run ``ask.ask()`` (or vector-only retrieval if no Groq key) and record history."""
    clean_q = question_text.strip()
    if not clean_q:
        st.warning("Please enter a question.")
        return

    try:
        emb_model = get_embedding_model()
        if client is None:
            hits = ask.retrieve_relevant_notes(clean_q, model=emb_model)
            if not hits:
                answer = (
                    "No matching notes exceeded the retrieval threshold. "
                    "(Configure `GROQ_API_KEY` to enable full AI synthesis.)"
                )
            else:
                answer = (
                    "**Vector-only preview** (`GROQ_API_KEY` not configured — showing top "
                    f"{len(hits)} matching notes below)."
                )
            result = {
                "question": clean_q,
                "answer": answer,
                "sources": [
                    {
                        "id": h["id"],
                        "title": h["title"],
                        "category": h["category"],
                        "score": h["score"],
                        "wiki_path": h["wiki_path"],
                        "excerpt": (h.get("body") or "")[:400],
                    }
                    for h in hits
                ],
                "model": "vector-only",
            }
        else:
            with st.spinner("Searching your brain and synthesizing answer..."):
                result = ask.ask(
                    clean_q,
                    model=emb_model,
                    client=client,
                )
        st.session_state.qa_history.insert(0, result)
    except Exception as exc:
        logger.exception("Oracle query failed")
        st.error(f"Could not complete search: {exc}")


def _retry_unprocessed_captures(
    unprocessed: list[dict[str, Any]],
    client: Groq | None,
) -> None:
    """Re-run classification, linking, and graph export on pending raw captures."""
    if client is None:
        st.warning("Configure `GROQ_API_KEY` before retrying unprocessed captures.")
        return

    st.session_state.pipeline_busy = True
    succeeded = 0
    failed = 0
    try:
        with st.status("Retrying unprocessed captures...", expanded=True) as status:
            for rec in unprocessed:
                cid = str(rec.get("id") or "")
                raw_path = config.RAW_DIR / f"{cid}.json"
                if not raw_path.is_file():
                    continue
                res = classify.process_capture(raw_path, client=client, reprocess=True)
                if res["status"] == "classified":
                    succeeded += 1
                    st.write(f":material/check_circle: {cid} -> {res['category']}")
                else:
                    failed += 1
                    st.write(f":material/error: {cid} -> {res.get('error')}")

            if succeeded > 0:
                link.link_notes(model=get_embedding_model())
                build_graph.export_graph()
                clear_app_caches()

            status.update(
                label=f"Retry complete: {succeeded} classified, {failed} failed",
                state="complete" if failed == 0 else "error",
                expanded=failed > 0,
            )
    except Exception as exc:
        logger.exception("Retry unprocessed failed")
        st.error(f"Retry failed: {exc}")
    finally:
        st.session_state.pipeline_busy = False

    if succeeded > 0:
        st.rerun()


# ---------------------------------------------------------------------------
# Main Workspace Tabs (Task 4.2.3)
# ---------------------------------------------------------------------------
wiki_by_id = {n["id"]: n for n in wiki_notes}
raw_captures = load_raw_captures()

tab_oracle, tab_graph, tab_explorer = st.tabs(
    [
        ":material/forum: Ask Your Brain",
        ":material/hub: Living Brain",
        ":material/library_books: Knowledge Explorer",
    ]
)

# --- Tab 1: Ask Your Brain (Oracle) ---
with tab_oracle:
    st.subheader("Ask your SecondSelf")
    starter_prompts = _build_starter_prompts(wiki_notes)
    st.caption("Try a starter question or ask anything in plain English:")
    with st.container(horizontal=True):
        for idx, prompt_text in enumerate(starter_prompts):
            if st.button(
                prompt_text,
                key=f"starter_prompt_{idx}",
                type="secondary",
            ):
                st.session_state["oracle_question_input"] = prompt_text
                _execute_oracle_query(prompt_text, groq_client)

    with st.form("oracle_query_form", clear_on_submit=False, border=False):
        q_col, btn_col = st.columns([5, 1])
        user_question = q_col.text_input(
            "Question",
            key="oracle_question_input",
            placeholder="e.g., How does SecondSelf prevent hallucinations in RAG?",
            label_visibility="collapsed",
        )
        ask_submitted = btn_col.form_submit_button(
            "Ask brain",
            type="primary",
            width="stretch",
            icon=":material/search:",
        )

    if ask_submitted:
        _execute_oracle_query(user_question, groq_client)

    if not st.session_state.qa_history:
        if not wiki_notes:
            st.info(
                "Your `wiki/` is currently empty. Capture and classify notes from the sidebar "
                "or retry pending items in **Knowledge Explorer** to start asking questions."
            )
        else:
            st.info("Ask a question above to synthesize an answer grounded in your notes.")
    else:
        for turn_idx, entry in enumerate(st.session_state.qa_history):
            with st.container(border=True):
                st.markdown(f"**Q:** {entry['question']}")
                st.markdown(entry["answer"])
                sources = entry.get("sources") or []
                if sources:
                    st.caption(
                        f"Sources ({len(sources)}) · Model: `{entry.get('model', '')}`"
                    )
                    for src in sources:
                        note_meta = (wiki_by_id.get(src["id"]) or {}).get("meta") or {}
                        src_tags = note_meta.get("tags") or []
                        header = (
                            f"{src['title']} — {src['category']} "
                            f"(score: {float(src['score']):.2f})"
                        )
                        with st.expander(header, expanded=turn_idx == 0 and len(sources) == 1):
                            if src_tags:
                                st.caption(
                                    "Tags: " + ", ".join(f"`#{t}`" for t in src_tags)
                                )
                            if src.get("excerpt"):
                                st.markdown(src["excerpt"])
                            st.caption(f"Path: `{src.get('wiki_path', '')}`")


# --- Tab 2: Living Brain (Graph) ---
with tab_graph:
    legend_cols = st.columns(len(config.PARA_CATEGORIES))
    for col, cat in zip(legend_cols, config.PARA_CATEGORIES):
        color = config.PARA_COLORS[cat]
        col.markdown(
            f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
            f"background:{color};margin-right:6px;'></span>**{cat}**",
            unsafe_allow_html=True,
        )

    if not filtered_nodes:
        st.info(
            "No notes match the active filters (or `wiki/` is currently empty). "
            "Adjust sidebar filters or capture a note to visualize the Living Brain."
        )
    else:
        graph_html = graph_component.render_graph_html(filtered_graph, height_px=700)
        st.iframe(graph_html, height=700, width="stretch")

        st.subheader(":material/article: Note inspector")
        inspector_options = [n["id"] for n in filtered_nodes]
        current_selected = st.session_state.selected_node_id
        default_idx = (
            inspector_options.index(current_selected)
            if current_selected in inspector_options
            else 0
        )
        inspected_id = st.selectbox(
            "Inspect note",
            options=inspector_options,
            index=default_idx,
            format_func=lambda nid: f"{node_lookup[nid]['label']} [{node_lookup[nid]['category']}]",
            key="note_inspector_select",
        )
        inspected_node = node_lookup[inspected_id]

        with st.container(border=True):
            st.markdown(f"### {inspected_node['label']}")
            meta_parts = [
                f"**Category:** `{inspected_node['category']}`",
                f"**Degree:** `{inspected_node['degree']}`",
            ]
            if inspected_node.get("tags"):
                meta_parts.append(
                    "**Tags:** " + ", ".join(f"`#{t}`" for t in inspected_node["tags"])
                )
            st.markdown(" · ".join(meta_parts))

            if inspected_node.get("summary"):
                st.info(inspected_node["summary"])

            origin = inspected_node.get("source_origin") or ""
            if origin:
                st.caption(f"Source ({inspected_node.get('source_type', 'note')}): {origin}")

            # Connected neighbor chips
            neighbor_edges = [
                e
                for e in (filtered_graph.get("edges") or [])
                if e["source"] == inspected_id or e["target"] == inspected_id
            ]
            if neighbor_edges:
                st.caption("Linked notes (click to jump):")
                with st.container(horizontal=True):
                    for edge in sorted(
                        neighbor_edges,
                        key=lambda item: -float(item.get("weight", 0.0)),
                    ):
                        nb_id = (
                            edge["target"]
                            if edge["source"] == inspected_id
                            else edge["source"]
                        )
                        nb_node = node_lookup.get(nb_id)
                        if nb_node:
                            st.button(
                                f"{nb_node['label']} ({float(edge['weight']):.2f})",
                                key=f"jump_nb_{inspected_id}_{nb_id}",
                                on_click=_select_focus_node,
                                args=(nb_id,),
                            )

            st.divider()
            st.markdown(inspected_node.get("full_content") or "")


# --- Tab 3: Knowledge Explorer ---
with tab_explorer:
    exp_wiki_col, exp_raw_col = st.columns([3, 2])

    with exp_wiki_col:
        st.subheader(":material/folder_open: Wiki by PARA")
        if not wiki_notes:
            st.info("No classified notes in `wiki/` yet.")
        else:
            notes_by_cat: dict[str, list[dict[str, Any]]] = {
                cat: [] for cat in config.PARA_CATEGORIES
            }
            for note in wiki_notes:
                cat = str((note.get("meta") or {}).get("category") or "Resources")
                notes_by_cat.setdefault(cat, []).append(note)

            for cat in config.PARA_CATEGORIES:
                cat_notes = notes_by_cat.get(cat) or []
                with st.expander(f"{cat} ({len(cat_notes)})", expanded=bool(cat_notes)):
                    if not cat_notes:
                        st.caption(f"No notes in `{cat}`.")
                    for note in cat_notes:
                        meta = note.get("meta") or {}
                        title = meta.get("title") or note["id"]
                        tags = meta.get("tags") or []
                        links = meta.get("links") or []
                        with st.container(border=True):
                            st.markdown(f"**{title}**")
                            if meta.get("summary"):
                                st.caption(meta["summary"])
                            detail_line = f"`{note['wiki_path']}` · Links: {len(links)}"
                            if tags:
                                detail_line += " · " + ", ".join(f"`#{t}`" for t in tags)
                            st.caption(detail_line)
                            with st.expander("Preview Markdown", expanded=False):
                                st.markdown(note.get("body") or "")

    with exp_raw_col:
        st.subheader(":material/inventory_2: Raw captures")
        unprocessed_raw = [
            rec
            for rec in raw_captures
            if not (rec.get("pipeline_state") or {}).get("classified")
        ]
        r_m1, r_m2 = st.columns(2)
        r_m1.metric("Total raw", len(raw_captures))
        r_m2.metric("Pending / failed", len(unprocessed_raw))

        if unprocessed_raw:
            if st.button(
                f"Retry unprocessed ({len(unprocessed_raw)})",
                type="primary",
                width="stretch",
                icon=":material/refresh:",
                disabled=st.session_state.pipeline_busy or groq_client is None,
            ):
                _retry_unprocessed_captures(unprocessed_raw, groq_client)

        if not raw_captures:
            st.info("No raw captures recorded yet.")
        else:
            for rec in raw_captures:
                pstate = rec.get("pipeline_state") or {}
                is_done = bool(pstate.get("classified"))
                status_badge = ":green[Classified]" if is_done else ":orange[Pending]"
                title_hint = rec.get("title_hint") or rec.get("id")
                with st.expander(
                    f"[{rec.get('source_type', 'note')}] {title_hint}",
                    expanded=False,
                ):
                    st.markdown(
                        f"**ID:** `{rec.get('id')}` · **Status:** {status_badge}"
                    )
                    st.caption(f"Created: {rec.get('created_at', '')}")
                    if pstate.get("wiki_path"):
                        st.caption(f"Wiki path: `{pstate['wiki_path']}`")
                    if pstate.get("last_error"):
                        st.error(f"Last error: {pstate['last_error']}")
                    excerpt = str(rec.get("extracted_text") or "")[:300]
                    if excerpt:
                        st.text(excerpt + ("..." if len(rec.get("extracted_text", "")) > 300 else ""))
