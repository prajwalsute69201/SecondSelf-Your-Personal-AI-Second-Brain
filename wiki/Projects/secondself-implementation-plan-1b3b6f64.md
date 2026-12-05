---
id: 20261204T150938Z_1b3b6f64
title: SecondSelf Implementation Plan
category: Projects
tags:
- implementation
- secondself
- ai
- roadmap
- project
summary: A phased execution roadmap detailing repository scaffolding, capture pipeline,
  classification, linking, graph building, and deployment tasks to build and publicly
  launch the SecondSelf personal AI brain.
source_type: file
source_origin: DOCS/IMPLEMENTATION_PLAN.MD
created_at: '2026-12-04T15:09:38.380327+00:00'
updated_at: '2026-12-05T11:56:05.786996+00:00'
links:
- target_id: 20261204T144728Z_ad3e6b2b
  target_title: SecondSelf Architecture Specification
  score: 0.835
- target_id: 20261204T144727Z_83ea4b5e
  target_title: SecondSelf AI Brain Project
  score: 0.666
- target_id: 20261204T144729Z_c12ec348
  target_title: Architecture Decision Records for SecondSelf
  score: 0.601
- target_id: 20261204T150937Z_a843d045
  target_title: Engineering Conventions Reference
  score: 0.526
- target_id: 20261205T103917Z_8c2891f6
  target_title: SecondSelf Launch Preparation Checklist
  score: 0.491
---

# SecondSelf Implementation Plan

> **Summary:** A phased execution roadmap detailing repository scaffolding, capture pipeline, classification, linking, graph building, and deployment tasks to build and publicly launch the SecondSelf personal AI brain.  
> **Source:** DOCS/IMPLEMENTATION_PLAN.MD

## Content
# Implementation Plan: SecondSelf — Personal AI Second Brain

> **Reference Documents:**  
> - [PROBLEM_STATEMENT.md](file:///d:/New%20folder%20(2)/DOCS/PROBLEM_STATEMENT.md)  
> - [ARCHITECTURE.MD](file:///d:/New%20folder%20(2)/DOCS/ARCHITECTURE.MD)  
> **Goal:** Step-by-step engineering execution plan to build, verify on real personal data, and publicly deploy SecondSelf across Phases 0–4.

---

## 1. Execution Roadmap & Dependency Flow

Each phase builds directly on the artifacts produced by the previous phase. Do not skip real-data testing between weeks—each week's output (`raw/`, `wiki/`, `graph.json`) is the next week's input.

```mermaid
flowchart LR
    P0["Phase 0\nScaffold & Config"] --> W1["Week 1\ncapture.py → raw/"]
    W1 --> W21["Week 2.1\nclassify.py → wiki/"]
    W21 --> W22["Week 2.2\nlink.py → .cache/ + [[links]]"]
    W22 --> W31["Week 3.1\nbuild_graph.py → graph.json"]
    W31 --> W32["Week 3.2\ngraph_component.py (vis-network)"]
    W22 --> W41["Week 4.1\nask.py (RAG Q&A)"]
    W32 --> W42["Week 4.2\napp.py (Streamlit UI)"]
    W41 --> W42
    W42 --> DEP["Release\nCloud Deploy + README"]
```

---

## 2. Phase 0 — Repository Scaffolding & Shared Configuration

**Objective:** Establish the directory layout, dependencies, environment templates, and centralized configuration module before writing feature code.

### Tasks

1. **Create Folder Structure**
   - Create `raw/`, `raw/assets/`, `wiki/Projects/`, `wiki/Areas/`, `wiki/Resources/`, `wiki/Archives/`, `.cache/`, and `.streamlit/`.
   - Add `.gitkeep` in empty folders (`raw/assets/`, `wiki/*/`).
2. **Author Environment & Ignore Files**
   - `.gitignore`: ignore `.env`, `.streamlit/secrets.toml`, `.cache/`, `__pycache__/`, `.venv/`, `*.pyc`.
   - `.env.example`: template for `GROQ_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `SIMILARITY_THRESHOLD`.
   - `.streamlit/secrets.toml.example`: matching template for Streamlit Cloud secrets.
   - `.streamlit/config.toml`: dark/slate theme configuration suited for the Living Brain graph UI.
3. **Define Dependencies (`requirements.txt`)**
   - Include: `streamlit`, `groq`, `sentence-transformers`, `numpy`, `pyyaml`, `python-dotenv`, `requests`, `beautifulsoup4`, `pypdf`.
   - For Streamlit Cloud / CPU-only environments, add `--extra-index-url https://download.pytorch.org/whl/cpu` (or pin CPU torch) to avoid multi-GB CUDA downloads.
4. **Implement `config.py`**
   - Resolve configuration with precedence: `st.secrets` (guarded when Streamlit runtime isn't active) → `os.environ` (`.env` via `load_dotenv()`) → defaults defined in [ARCHITECTURE.MD Section 6](file:///d:/New%20folder%20(2)/DOCS/ARCHITECTURE.MD).
   - Export canonical `Path` objects (`BASE_DIR`, `RAW_DIR`, `RAW_ASSETS_DIR`, `WIKI_DIR`, `CACHE_DIR`, `GRAPH_PATH`) and ensure directories are auto-created on import/init.

### Phase 0 Verification
- Create virtual environment, install `requirements.txt`, and run `python -c "import config; print(config.WIKI_DIR)"` without errors.

---

## 3. Phase 1 (Week 1) — The Archivist: Capture Pipeline

**Objective:** Ship `capture.py` so one command captures any note, URL, or file into `raw/` with a unique ID and timestamp, and populate `raw/` with 10+ real personal items.

### Tasks

1. **Implement ID, Timestamp & Hash Utilities (`capture.py`)**
   - `generate_capture_id() -> str`: return `YYYYMMDDTHHMMSSZ_<8-hex>` in UTC.
   - `compute_content_hash(text: str) -> str`: normalize whitespace and return `sha256:<hex>`.
   - `is_duplicate(content_hash: str) -> Path | None`: scan `raw/*.json` to avoid accidental duplicate captures (overridable via `--force`).
2. **Implement Input Auto-Detection & Extraction Adapters**
   - `detect_source_type(target: str, explicit_type: str | None) -> Literal["note", "link", "file"]`:
     - Check explicit `--type`, then valid `http/https` URL, then `Path(target).exists()`, else `"note"`.
   - `extract_note(text: str) -> dict`: return cleaned text and first-line `title_hint`.
   - `extract_link(url: str) -> dict`:
     - Fetch with `requests.get(url, timeout=10, headers={"User-Agent": ...})`.
     - Parse HTML with `BeautifulSoup`: extract `<title>`, meta description, and main readable text (stripping `<script>`, `<style>`, `<nav>`, `<footer>`).
     - Fallback gracefully on HTTP errors/timeouts/JS-only pages by saving the URL + error note in `pipeline_state` instead of crashing.
   - `extract_file(file_path: Path) -> dict`:
     - Sanitize filename and copy original artifact to `raw/assets/<id>_<safe_name>`.
     - Extract text for `.txt`/`.md` (UTF-8 with `errors="replace"`) and `.pdf` (`pypdf.PdfReader`).
     - For unsupported binary files (e.g., images), store metadata + filename as `extracted_text` so classification still succeeds.
3. **Implement Persistence & CLI Entrypoint**
   - `capture(target: str, source_type: str | None = None, title: str | None = None, force: bool = False) -> dict`: writes `raw/<id>.json` matching the schema in [ARCHITECTURE.MD Section 3.1](file:///d:/New%20folder%20(2)/DOCS/ARCHITECTURE.MD).
   - `argparse` CLI: `python capture.py "<note|url|path>" [--type ...] [--title ...] [--force]`.
4. **Real-Data Milestone Run**
   - Capture **10+ real items** across all three types (e.g., 4+ personal notes/ideas, 4+ real bookmarks/articles, 2+ real local `.md`/`.txt`/`.pdf` files).

### Week 1 Exit Gate
- [ ] `raw/` and `wiki/` structure exists
- [ ] `python capture.py` handles notes, links, and files
- [ ] Every `raw/*.json` file contains `id`, `created_at`, `source_type`, `extracted_text`, and `content_hash`
- [ ] 10+ real items captured in `raw/`

---

## 4. Phase 2 (Week 2) — The Librarian: Classification & Auto-Linking

**Objective:** Build `classify.py` and `link.py` to turn raw captures into an organized, auto-linked PARA wiki across 15+ real items.

### Step 2.1 — Auto-Classification & Filing (`classify.py`)

1. **Shared Wiki Markdown Helper** (inside `classify.py` or a small `wiki_utils.py` helper)
   - Implement `parse_wiki_note(path: Path) -> tuple[dict, str]` and `write_wiki_note(path: Path, frontmatter: dict, body: str)` using `pyyaml` (`yaml.safe_load` / `yaml.safe_dump`) so frontmatter parsing is reliable across `classify.py`, `link.py`, `build_graph.py`, and `ask.py`.
2. **Implement Groq Llama 3 Classification**
   - `build_classification_input(raw_record: dict) -> str`: apply *Head + Tail* truncation (first `6,000` chars + last `2,000` chars) so large PDFs fit comfortably in prompt context.
   - `classify_capture(raw_record: dict, client: Groq | None = None) -> dict`:
     - Send system prompt encoding the **PARA rubric** (Projects, Areas, Resources, Archives) and strict JSON schema (`title`, `category`, `tags`, `summary`).
     - Use `response_format={"type": "json_object"}`.
     - Validate category is one of `{"Projects", "Areas", "Resources", "Archives"}`, normalize tags to lowercase kebab-case (max 5 tags), and retry up to 3 times with exponential backoff on HTTP 429/transient errors.
     - Fallback to `Resources` + `["unclassified"]` on unrecoverable parse failure.
3. **Implement Filing & State Tracking**
   - Generate collision-free filename `<slug>-<short_id>.md` inside `wiki/<category>/`.
   - Render Markdown body (`# Title`, summary callout, source reference, `## Content`, empty `## Related Notes`).
   - Update `raw/<id>.json` (`pipeline_state.classified = True`, `pipeline_state.wiki_path = ...`).
   - CLI flags: `python classify.py [--all | --id <capture_id>] [--reprocess]`.

### Step 2.2 — Embeddings & Semantic Auto-Linking (`link.py`)

1. **Implement Incremental Embedding Index**
   - `get_embedding_model()` loading `all-MiniLM-L6-v2` with `normalize_embeddings=True`.
   - `compose_embedding_text(meta: dict, body: str) -> str`: combine `title`, `category`, `tags`, `summary`, and first `2,000` chars of body.
   - `sync_embeddings_index(notes: list[dict], model=None) -> tuple[np.ndarray, list[dict]]`:
     - Load existing `.cache/embeddings.npy` and `.cache/embeddings_meta.json` if present.
     - Hash each note's composed text (`text_hash`); encode only new or edited notes in batches; persist updated `.npy` and `meta.json`.
2. **Implement Pairwise Similarity & Idempotent Link Insertion**
   - Compute cosine similarity matrix $S = E \cdot E^T$ with diagonal set to `-1.0`.
   - For each note $i$, select up to `MAX_LINKS_PER_NOTE` (`5`) neighbors where $S_{i,j} \ge \tau$ (`0.45`).
   - Symmetrize links ($A \leftrightarrow B$) so relationships are bidirectional.
   - Update each note's YAML `links` array and regenerate only the `## Related Notes` section (`- [[Target Title]] (\`target_id\`, similarity: \`0.74\`)`), leaving user-edited `## Content` untouched.
   - CLI flags: `python link.py [--threshold 0.45] [--max-links 5] [--rebuild-cache]`.
3. **Real-Data Milestone Run**
   - Capture 5+ additional real items (total **15+ real items**), run `python classify.py` then `python link.py`.
   - Inspect `wiki/` folders to verify PARA accuracy, tag quality, and sensible semantic links; tune default `SIMILARITY_THRESHOLD` if links are too sparse or too noisy.

### Week 2 Exit Gate
- [ ] Every raw capture receives PARA category, tags, and one-line summary automatically
- [ ] `wiki/{Projects,Areas,Resources,Archives}/` contains organized Markdown notes
- [ ] `.cache/embeddings.npy` and `embeddings_meta.json` are generated cleanly
- [ ] Related notes are bidirectionally auto-linked without duplicate entries on re-runs
- [ ] Verified on 15+ real captured items

---

## 5. Phase 3 (Week 3) — The Cartographer: Graph Model & Interactive Visualization

**Objective:** Convert `wiki/` into `graph.json` (`build_graph.py`) and render an interactive, pulsing, hoverable force-directed graph (`graph_component.py`).

### Step 3.1 — Graph Data Builder (`build_graph.py`)

1. **Parse Wiki & Build Graph**
   - Scan `wiki/**/*.md`, parse frontmatter + body.
   - Build `nodes` list with: `id`, `label`, `category`, `tags`, `summary`, `content_preview` (first 500 chars), `full_content`, `source_type`, `source_origin`, `created_at`, `wiki_path`, and initialized `degree: 0`.
   - Collect edges from:
     - Frontmatter `links` (`type: "semantic"`, `weight: score`).
     - Manual `[[Title]]` wikilinks found in body (`type: "explicit"`, `weight: 1.0`).
   - Deduplicate undirected edges using canonical ID `f"{min(src, dst)}__{max(src, dst)}"` (keeping max weight if both exist).
   - Compute final `degree` per node and `metadata` summary (`node_count`, `edge_count`, per-category counts, `generated_at`).
2. **Export `graph.json`**
   - Write deterministic JSON to `graph.json` (and support `build_graph(categories=..., tags=..., min_weight=...) -> dict` for live filtering in `app.py`).
   - CLI: `python build_graph.py [--output graph.json]`.

### Step 3.2 — Interactive Force-Directed Graph (`graph_component.py`)

1. **Design `render_graph_html(graph_data: dict, height_px: int = 680) -> str`**
   - Embed `vis-network` JS/CSS in a self-contained HTML template populated with serialized `nodes` and `edges`.
   - **Visual Styling:**
     - Map PARA categories to distinct colors (`Projects`: `#FF6B6B`, `Areas`: `#4ECDC4`, `Resources`: `#7C83FD`, `Archives`: `#94A3B8`).
     - Scale node radius by `degree` (`14 + min(degree * 4, 24)`).
     - Style edges with opacity/width proportional to similarity `weight`.
   - **Living Brain Animation:**
     - Hook `network.on("beforeDrawing", ctx => ...)` with `requestAnimationFrame` to draw soft pulsing concentric halo rings around nodes (phase-shifted per node, intensified on hovered/selected nodes and their neighbors).
   - **Interactivity:**
     - Enable Barnes-Hut force-directed physics, drag-and-drop nodes, scroll-wheel zoom, and fit-to-screen button.
     - Build rich HTML hover tooltip (`title` attribute or floating DOM card) displaying Note Title, PARA badge, tags, summary, and content excerpt.
     - Add an in-canvas search/focus bar or node-click detail overlay inside the HTML component so users can also click any node directly inside the graph view to read its full note without page reload latency.
2. **Standalone Smoke Test**
   - Add a `--preview` flag or small `preview_graph.py` / `build_graph.py --html preview.html` option to verify the Week 3 deliverable directly in a browser before integrating into Streamlit.

### Week 3 Exit Gate
- [ ] `python build_graph.py` produces valid `graph.json` from real `wiki/` notes
- [ ] Force-directed graph renders cleanly from `graph.json`
- [ ] Nodes pulse visually, hover reveals note content, and drag + zoom work smoothly
- [ ] Verified on real notes (not dummy data)

---

## 6. Phase 4 (Week 4) — The Oracle: RAG Q&A, Streamlit App & Deployment

**Objective:** Implement `ask.py`, assemble the unified `app.py` Streamlit product, deploy to a public URL, and verify end-to-end execution.

### Step 4.1 — Retrieval-Augmented Q&A (`ask.py`)

1. **Implement Hybrid Retrieval**
   - `retrieve_relevant_notes(question: str, top_k: int = 5, min_score: float = 0.25, model=None) -> list[dict]`:
     - Encode `question` with `all-MiniLM-L6-v2` (normalized).
     - Compute cosine similarity against `.cache/embeddings.npy` (auto-rebuilding index via `link.py` if missing).
     - Compute lightweight keyword/tag overlap score against note `title` + `tags`.
     - Combine: `final_score = 0.85 * cosine + 0.15 * keyword_overlap`.
     - Filter by `min_score` and return `top_k` candidates.
2. **Implement Context Assembly & Grounded Synthesis (`ask()`)**
   - For long notes (`> 1,500` chars), split body into overlapping ~500-char chunks and pick the highest-scoring chunks against the query vector.
   - Wrap retrieved excerpts in `<note id="..." title="..." category="...">...</note>` tags within a `6,000`-token budget.
   - Handle empty wiki or zero hits above `min_score` cleanly without calling the LLM.
   - Call Groq Llama 3 with a strict grounding system prompt requiring inline `[Note Title]` citations and refusing to invent facts outside retrieved notes.
   - Return structured dict `{question, answer, sources, model}` and expose CLI `python ask.py "Your question here"`.
3. **Real-Data Q&A Test**
   - Test `ask()` against 5+ real questions spanning your captured notes (including multi-note synthesis questions and an out-of-scope question to confirm honest "not in your notes" behavior).

### Step 4.2 — Unified Streamlit Application (`app.py`)

1. **Resource & Data Caching**
   - `@st.cache_resource`: load `SentenceTransformer` and `Groq` client once per server process.
   - `@st.cache_data`: load `graph.json` and parsed wiki metadata.
2. **Build Sidebar (Live Pipeline + Filters)**
   - **Quick Capture Panel:** Mode selector (`Note` | `Link` | `File`), inputs, and `"Capture & Process"` submit button.
   - **End-to-End Orchestration Helper (`run_full_pipeline`):** Inside `st.status("Processing into SecondSelf...")`, execute `capture() → classify_capture() → link_notes() → build_graph()`, then call `st.cache_data.clear()` and `st.rerun()`.
   - **Graph Controls:** PARA category multiselect, tag filter, similarity threshold slider (filters visible edges dynamically), and node search selector.
   - **Knowledge Metrics:** Total notes, total links, and breakdown by PARA category.
3. **Build Main Workspace Tabs**
   - **Tab 1 — Ask Your Brain (Oracle):** Question input, suggested starter prompts generated from top tags, streamed/rendered Markdown answer with citations, and expandable source cards showing score, PARA badge, tags, and excerpt.
   - **Tab 2 — Living Brain (Graph):** Render `graph_component.render_graph_html(filtered_graph)` via `st.components.v1.html(..., height=700)` + PARA color legend + **Note Inspector** selectbox showing full Markdown, metadata, source URL, and clickable linked neighbors.
   - **Tab 3 — Knowledge Explorer:** Browse all `wiki/` notes grouped by PARA and inspect `raw/` capture records (with a `"Retry Unprocessed"` button if any raw items failed earlier).

### Step 4.3 — Public Deployment & Documentation

1. **Pre-Deployment Readiness**
   - Ensure real populated `raw/`, `wiki/`, and `graph.json` (15+ notes) are committed so the public app boots directly into a rich, working knowledge graph.
   - Verify app gracefully handles missing `GROQ_API_KEY` (displays warning banner while keeping graph browsing and vector retrieval functional).
2. **Deploy to Public Platform**
   - **Option A — Streamlit Community Cloud (Recommended):** Connect GitHub repo, set entrypoint `app.py`, add `GROQ_API_KEY` in App Settings → Secrets.
   - **Option B — Hugging Face Spaces (Streamlit SDK):** Push repo with `README.md` HF frontmatter (`sdk: streamlit`, `app_file: app.py`), set `GROQ_API_KEY` in Space Secrets.
3. **Live Verification & `README.md`**
   - Open public URL in an incognito browser: verify graph renders with hover/drag/zoom, run real Q&A queries, and submit a live note capture to verify end-to-end `capture → classify → link → graph → ask` in production.
   - Write `README.md` with project overview, architecture diagram/summary, local setup instructions, CLI reference, and the live public URL.

### Week 4 & Final Deliverables Exit Gate
- [ ] `ask()` returns cited answers synthesized from real wiki notes
- [ ] `app.py` unifies interactive graph, ask-anything search bar, and live capture pipeline
- [ ] Deployed live on Streamlit Cloud / HF Spaces with working public URL
- [ ] End-to-end flow (`capture → classify → link → graph → ask`) verified in deployed app
- [ ] Public GitHub repo with clean `README.md` and setup instructions

---

## 7. Risk Register & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Groq API rate limits / transient errors** | Classification or Q&A fails mid-batch | Retry with exponential backoff; support fallback model `llama-3.1-8b-instant`; track `pipeline_state` in `raw/*.json` for safe resume. |
| **Cloud memory / build timeout from PyTorch CUDA wheels** | Deployment fails on free Streamlit Cloud tier | Use CPU-only PyTorch index in `requirements.txt` (`--extra-index-url https://download.pytorch.org/whl/cpu`) and cache `SentenceTransformer` via `@st.cache_resource`. |
| **Target URL blocks scraping (403 / JS-only SPA)** | Link capture fails or stores empty text | Wrap extraction in `try/except`; fall back to saving URL + `<title>`/meta tags or user-supplied description so capture never aborts. |
| **Graph too dense ("hairball") or too disconnected** | Poor visual UX in Week 3 | Default `SIMILARITY_THRESHOLD = 0.45` and cap `MAX_LINKS_PER_NOTE = 5`; expose interactive threshold slider in `app.py`. |
| **Ephemeral disk resets on free cloud sleep** | Live captures via public URL disappear after container restart | Commit baseline real dataset (`raw/`, `wiki/`, `graph.json`) in Git so the public demo always boots cleanly; document ephemeral session behavior in `README.md`. |

## Related Notes
- [[SecondSelf Architecture Specification]] (`20261204T144728Z_ad3e6b2b`, similarity: `0.83`)
- [[SecondSelf AI Brain Project]] (`20261204T144727Z_83ea4b5e`, similarity: `0.67`)
- [[Architecture Decision Records for SecondSelf]] (`20261204T144729Z_c12ec348`, similarity: `0.60`)
- [[Engineering Conventions Reference]] (`20261204T150937Z_a843d045`, similarity: `0.53`)
- [[SecondSelf Launch Preparation Checklist]] (`20261205T103917Z_8c2891f6`, similarity: `0.49`)
