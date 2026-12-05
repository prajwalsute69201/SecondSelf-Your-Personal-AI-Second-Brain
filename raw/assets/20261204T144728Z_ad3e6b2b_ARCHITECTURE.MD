# Architecture Specification: SecondSelf — Personal AI Second Brain

> **Source Specification:** [PROBLEM_STATEMENT.md](file:///d:/New%20folder%20(2)/DOCS/PROBLEM_STATEMENT.md)  
> **Document Scope:** End-to-end technical architecture covering Weeks 1–4 (Ingestion, AI Classification & Auto-Linking, Interactive Graph Visualization, RAG Q&A, Streamlit UI, and Public Cloud Deployment).

---

## 1. System Overview & Architectural Principles

**SecondSelf** is a local-first, AI-augmented personal knowledge management (PKM) pipeline and interactive web application. It transforms unstructured captures (notes, URLs, files) into a self-organizing, semantically linked Markdown wiki, renders that knowledge as a live force-directed graph, and exposes a Retrieval-Augmented Generation (RAG) interface (`ask()`) deployed to a public URL.

### Core Design Principles

1. **Plain-Text & File-First Storage:** All raw captures (`raw/`) and organized knowledge (`wiki/`) are stored as inspectable, version-controllable JSON and Markdown files with YAML frontmatter. No external database server is required.
2. **Pipeline Modularity:** Every weekly milestone (`capture.py`, `classify.py`, `link.py`, `build_graph.py`, `ask.py`) is an independent, composable Python module with both a CLI entrypoint and a clean Python API imported by `app.py`.
3. **Zero-Cost AI Stack:**
   - **LLM Inference (Classification & RAG Synthesis):** Groq API (Llama 3 family, e.g., `llama-3.3-70b-versatile` or `llama-3.1-8b-instant`).
   - **Embeddings (Auto-Linking & Retrieval):** Local `sentence-transformers` (`all-MiniLM-L6-v2`) running on CPU—zero API cost, deterministic, and offline-capable once cached.
4. **Idempotent & Incremental Processing:** Re-running classification, linking, or graph building does not duplicate notes, corrupt manual edits, or insert duplicate links.
5. **Single-Command / Single-Click End-to-End Flow:** Both CLI workflows and the deployed Streamlit app execute the full `capture → classify → link → graph → ask` lifecycle seamlessly.

### High-Level System Architecture

```mermaid
flowchart TD
    subgraph Inputs["1. Capture Sources"]
        N["Plain Text Note"]
        U["Web URL / Bookmark"]
        F["Local File (PDF / MD / TXT)"]
    end

    subgraph Week1["Week 1: The Archivist (capture.py)"]
        ING["Content Extractor & Normalizer"]
        RAW[("raw/<id>.json\n+ raw/assets/")]
    end

    subgraph Week2["Week 2: The Librarian"]
        CLS["classify.py\n(Groq / Llama 3: PARA, Tags, Summary)"]
        WIKI[("wiki/{Projects,Areas,Resources,Archives}/\n<slug>-<short_id>.md")]
        EMB["link.py\n(sentence-transformers: all-MiniLM-L6-v2)"]
        VEC[("embeddings_index.npz\n+ embeddings_meta.json")]
    end

    subgraph Week3["Week 3: The Cartographer"]
        BLD["build_graph.py\n(Parser & Graph Builder)"]
        JSON[("graph.json\n(nodes + edges + stats)")]
        VIS["Interactive Force-Directed Graph\n(vis-network / Cytoscape.js)"]
    end

    subgraph Week4["Week 4: The Oracle"]
        ASK["ask.py\n(Vector Retrieval + Grounded LLM Synthesis)"]
        APP["app.py\n(Unified Streamlit App)"]
        CLOUD["Public Deployment\n(Streamlit Cloud / HF Spaces)"]
    end

    N & U & F --> ING --> RAW
    RAW --> CLS --> WIKI
    WIKI --> EMB --> VEC
    EMB <-->|"Cosine Similarity >= τ\nAuto-insert [[links]]"| WIKI
    WIKI --> BLD --> JSON --> VIS
    VEC --> ASK
    WIKI --> ASK
    VIS --> APP
    ASK --> APP
    ING -.->|"Live in-app capture"| APP
    APP --> CLOUD
```

---

## 2. Repository & Directory Structure

The repository structure extends the baseline layout in `PROBLEM_STATEMENT.md` with explicit subdirectories for PARA organization, binary attachments, cached embeddings, and configuration:

```text
secondself/
├── DOCS/
│   ├── PROBLEM_STATEMENT.md        # Milestone & acceptance specifications
│   └── ARCHITECTURE.MD             # This architecture document
├── raw/                            # Week 1: Immutable raw captures
│   ├── 20261204T140000Z_a1b2c3d4.json
│   └── assets/                     # Copied binary files (e.g., PDFs, images)
├── wiki/                           # Week 2: Self-organizing PARA knowledge base
│   ├── Projects/
│   ├── Areas/
│   ├── Resources/
│   └── Archives/
├── .cache/                         # Local vector & index cache (gitignored or prebuilt)
│   ├── embeddings.npy              # Float32 matrix (N x 384), L2-normalized
│   └── embeddings_meta.json        # Ordered mapping: row_idx -> note_id, content_hash
├── .streamlit/
│   ├── config.toml                 # Theme & server settings
│   └── secrets.toml.example        # Template for GROQ_API_KEY
├── capture.py                      # Week 1: Unified note/link/file capture CLI & API
├── classify.py                     # Week 2.1: Groq Llama 3 PARA classification & filing
├── link.py                         # Week 2.2: Embeddings computation & semantic linking
├── build_graph.py                  # Week 3.1: Wiki -> graph.json exporter
├── graph_component.py              # Week 3.2: vis-network / Cytoscape.js HTML/JS builder
├── graph.json                      # Week 3.1: Exported graph payload
├── ask.py                          # Week 4.1: Retrieval-augmented Q&A (ask())
├── config.py                       # Shared settings, paths, env/secrets resolution
├── app.py                          # Week 4.2: Unified Streamlit web application
├── requirements.txt                # Pinned Python dependencies
├── .env.example                    # Local environment variable template
└── README.md                       # Setup, usage, and live URL documentation
```

---

## 3. Data Architecture & File Schemas

### 3.1 Raw Capture Record (`raw/<capture_id>.json`)

Every capture is assigned a sortable, collision-free ID combining UTC timestamp and an 8-character UUIDv4 suffix (e.g., `20261204T140512Z_9f3c1a2b`), guaranteeing chronological sorting and uniqueness.

```json
{
  "id": "20261204T140512Z_9f3c1a2b",
  "created_at": "2026-12-04T14:05:12.481920+00:00",
  "source_type": "link",
  "source_origin": "https://example.com/article-on-rag",
  "title_hint": "Building Reliable RAG Pipelines",
  "raw_content": "https://example.com/article-on-rag",
  "extracted_text": "Full cleaned article text extracted during capture...",
  "asset_path": null,
  "content_hash": "sha256:e3b0c44298fc1c149afbf4c8996fb924...",
  "pipeline_state": {
    "classified": false,
    "wiki_path": null,
    "last_error": null
  }
}
```

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Unique identifier (`YYYYMMDDTHHMMSSZ_<8-hex>`). |
| `created_at` | `string` | ISO-8601 UTC timestamp. |
| `source_type` | `enum` | One of `"note"`, `"link"`, `"file"`. |
| `source_origin` | `string` | `"cli"` / `"streamlit"`, URL, or original file path. |
| `raw_content` | `string` | Original text note, URL string, or original filename. |
| `extracted_text` | `string` | Normalized plain text ready for LLM classification and embedding. |
| `asset_path` | `string \| null` | Relative path inside `raw/assets/` if a binary file (e.g., PDF) was copied. |
| `content_hash` | `string` | SHA-256 of normalized content to prevent duplicate captures. |
| `pipeline_state` | `object` | Tracks processing status so failed items can be safely retried. |

---

### 3.2 Organized Wiki Note (`wiki/<PARA>/<slug>-<short_id>.md`)

Each processed capture produces one canonical Markdown file in the corresponding PARA directory (`Projects`, `Areas`, `Resources`, or `Archives`). Metadata lives in YAML frontmatter so both machines (`link.py`, `build_graph.py`, `ask.py`) and humans can read/edit notes effortlessly.

```markdown
---
id: 20261204T140512Z_9f3c1a2b
title: Building Reliable RAG Pipelines
category: Resources
tags:
  - rag
  - llm-architecture
  - retrieval
summary: Architectural patterns for chunking, hybrid retrieval, and citation-grounded LLM answers.
source_type: link
source_origin: https://example.com/article-on-rag
created_at: 2026-12-04T14:05:12+00:00
updated_at: 2026-12-04T14:06:02+00:00
links:
  - target_id: 20261201T091200Z_4d8e2c11
    target_title: Vector Similarity Thresholding Notes
    score: 0.742
---

# Building Reliable RAG Pipelines

> **Summary:** Architectural patterns for chunking, hybrid retrieval, and citation-grounded LLM answers.  
> **Source:** https://example.com/article-on-rag

## Content
Full cleaned note or extracted content...

## Related Notes
- [[Vector Similarity Thresholding Notes]] (`20261201T091200Z_4d8e2c11`, similarity: `0.74`)
```

---

### 3.3 Vector Embedding Index (`.cache/embeddings.npy` + `.cache/embeddings_meta.json`)

For a personal Second Brain (tens to thousands of notes), a dedicated vector database (Pinecone, Qdrant, Chroma) adds deployment friction and memory overhead on free cloud tiers. Instead, SecondSelf uses a **two-file NumPy + JSON index**:

- `.cache/embeddings.npy`: Contiguous `float32` array of shape `(N, 384)` where each row is an L2-normalized embedding vector from `all-MiniLM-L6-v2`.
- `.cache/embeddings_meta.json`: Ordered array of note descriptors matching row indices:
  ```json
  {
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "dimension": 384,
    "entries": [
      {
        "row": 0,
        "id": "20261204T140512Z_9f3c1a2b",
        "wiki_path": "wiki/Resources/building-reliable-rag-pipelines-9f3c1a2b.md",
        "text_hash": "sha256:..."
      }
    ]
  }
  ```
- **Why this works:** Because vectors are L2-normalized, cosine similarity between a query vector $q$ and all $N$ notes is a single matrix-vector dot product `embeddings @ q` executing in `< 1 ms` for $N \le 10,000$. If `.cache/` is absent on a fresh clone or cloud boot, `link.py` rebuilds it deterministically from `wiki/`.

---

### 3.4 Graph Export Schema (`graph.json`)

Produced by `build_graph.py` and consumed by the interactive `vis-network` / `Cytoscape.js` frontend:

```json
{
  "metadata": {
    "generated_at": "2026-12-04T14:10:00+00:00",
    "node_count": 18,
    "edge_count": 27,
    "categories": {
      "Projects": 4,
      "Areas": 5,
      "Resources": 7,
      "Archives": 2
    }
  },
  "nodes": [
    {
      "id": "20261204T140512Z_9f3c1a2b",
      "label": "Building Reliable RAG Pipelines",
      "category": "Resources",
      "tags": ["rag", "llm-architecture", "retrieval"],
      "summary": "Architectural patterns for chunking, hybrid retrieval, and citation-grounded LLM answers.",
      "content_preview": "First 500 chars of the note body for hover/inspector display...",
      "full_content": "Full markdown body for the side inspector panel...",
      "source_type": "link",
      "source_origin": "https://example.com/article-on-rag",
      "created_at": "2026-12-04T14:05:12+00:00",
      "degree": 3,
      "wiki_path": "wiki/Resources/building-reliable-rag-pipelines-9f3c1a2b.md"
    }
  ],
  "edges": [
    {
      "id": "20261201T091200Z_4d8e2c11__20261204T140512Z_9f3c1a2b",
      "source": "20261201T091200Z_4d8e2c11",
      "target": "20261204T140512Z_9f3c1a2b",
      "weight": 0.742,
      "type": "semantic"
    }
  ]
}
```

> **Note on Edge Deduplication:** Undirected semantic edges use a canonical sorted edge ID (`min(a, b) + "__" + max(a, b)`) so reciprocal links between Note A and Note B render as one weighted edge rather than overlapping duplicate lines.

---

## 4. Component Design (Weeks 1–4)

### 4.1 Week 1 — Ingestion Layer (`capture.py`)

**Responsibility:** Accept any note, URL, or file via one unified interface and persist a normalized capture record into `raw/`.

- **CLI Interface:**
  - `python capture.py "Quick thought about vector search"` → auto-detected as `note`
  - `python capture.py "https://arxiv.org/abs/2005.11401"` → auto-detected as `link`
  - `python capture.py ./papers/rag_survey.pdf` → auto-detected as `file`
  - Optional flags: `--type {note,link,file}`, `--title "..."`, `--process` (optional flag to immediately trigger classify + link + graph).
- **Input Auto-Detection Order:**
  1. Explicit `--type` if provided.
  2. Valid `http://` or `https://` URL (`urllib.parse`) → `link`.
  3. Existing filesystem path (`Path.exists()`) → `file`.
  4. Fallback → `note`.
- **Extraction Adapters:**
  - **Note:** Plain UTF-8 text normalization.
  - **Link:** Fetch HTML with `requests` (timeout `10s`, realistic `User-Agent`), extract `<title>` and readable body via `beautifulsoup4` / `trafilatura` (stripping `<script>`, `<style>`, `<nav>`). If a site blocks scraping (HTTP 403/429 or JS-only SPA), gracefully fall back to storing the URL + any available meta description so capture never fails silently.
  - **File:**
    - `.txt` / `.md`: Direct UTF-8 read.
    - `.pdf`: Text extraction via `pypdf` (page-by-page concatenation).
    - Copy original binary into `raw/assets/<id>_<filename>` so source artifacts are never lost.
- **Deduplication:** Compute SHA-256 of normalized content; warn/skip if an identical capture already exists unless `--force` is passed.

---

### 4.2 Week 2.1 — Classification & Filing Engine (`classify.py`)

**Responsibility:** Transform unprocessed records in `raw/` into structured PARA notes in `wiki/` using Groq + Llama 3.

- **LLM Integration:**
  - Provider: `groq` Python SDK (`Groq(api_key=...)`).
  - Default Model: `llama-3.3-70b-versatile` (configurable via `GROQ_MODEL`, with `llama-3.1-8b-instant` as a fast/rate-limit fallback).
  - Response Format: JSON mode (`response_format={"type": "json_object"}`) validated against a strict schema.
- **PARA Classification Prompt Rubric:**
  - **Projects:** Active initiatives with a concrete goal or deadline (e.g., coursework, app builds, sprint tasks).
  - **Areas:** Ongoing responsibilities or standards to maintain over time (e.g., health, finances, career growth, engineering craft).
  - **Resources:** Topics of interest, reference material, tutorials, papers, or reusable ideas.
  - **Archives:** Completed, inactive, or historical items from the other three categories.
- **Expected LLM JSON Output:**
  ```json
  {
    "title": "Concise descriptive title (max 8 words)",
    "category": "Projects | Areas | Resources | Archives",
    "tags": ["lowercase-tag-1", "lowercase-tag-2", "lowercase-tag-3"],
    "summary": "Single-sentence synthesis capturing the core insight."
  }
  ```
- **Context Budget & Truncation:** Long captures (e.g., 30-page PDFs) are truncated for classification using a *Head + Tail* strategy (first `6,000` chars + last `2,000` chars) while preserving the full `extracted_text` inside the generated `wiki/` Markdown file.
- **Slugification & Filing:** Generates a filesystem-safe slug (`re.sub(r'[^a-z0-9]+', '-', title.lower())[:50]`) + `short_id` (`<slug>-<8hex>.md`) inside `wiki/<category>/` to guarantee zero filename collisions.
- **Failure Handling:** Exponential backoff (3 retries) on Groq `429` rate limits. On parse failure, fall back to `Resources` with `["unclassified"]` tag rather than losing the note, and mark `raw/<id>.json` state accordingly.

---

### 4.3 Week 2.2 — Semantic Auto-Linking Engine (`link.py`)

**Responsibility:** Compute dense vector embeddings for all wiki notes and automatically create bidirectional semantic links between related notes.

- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, ~90 MB weights, fast CPU encoding).
- **Text Representation Embedded per Note:**
  ```text
  Title: {title}
  Category: {category}
  Tags: {', '.join(tags)}
  Summary: {summary}

  {body_truncated_to_2000_chars}
  ```
  Combining structured metadata with leading body prose produces high-signal similarity even when raw captures are short or noisy.
- **Linking Algorithm:**
  1. Scan `wiki/**/*.md`, parse YAML frontmatter + body, and compute `text_hash`.
  2. Reuse cached vectors from `.cache/embeddings.npy` for unchanged notes; encode only new/modified notes in batches.
  3. Compute pairwise cosine similarity matrix $S = E \cdot E^T$ (with diagonal masked to `-1`).
  4. For each note $i$, select candidate targets $j$ where $S_{i,j} \ge \tau$ (default $\tau = 0.45$, tunable via config/UI).
  5. Cap auto-links at `MAX_LINKS_PER_NOTE = 5` (top-$k$ by similarity) to prevent dense "hairball" graphs as the wiki grows.
  6. Symmetrize links (`A ↔ B`) in YAML frontmatter `links` and regenerate the `## Related Notes` Markdown block idempotently (preserving any user-written `## Content` above it).

---

### 4.4 Week 3 — Graph Data Builder & Interactive Visualization

#### 4.4.1 Graph Data Model (`build_graph.py`)

- Reads all Markdown files under `wiki/**/*.md`.
- Builds:
  - **Nodes:** Every wiki note becomes a node with `id`, `label`, `category`, `tags`, `summary`, `content_preview`, `full_content`, `degree`, and `wiki_path`.
  - **Edges:** Combines frontmatter `links` (semantic edges with `weight`) and any manually written `[[wikilinks]]` inside the Markdown body (explicit edges with `weight = 1.0`).
- Computes node `degree` (number of connected edges) so central "hub" concepts scale larger in the UI.
- Writes deterministic, pretty-printed `graph.json`.

#### 4.4.2 Interactive Graph Renderer (`graph_component.py`)

- **Library Choice:** **vis-network** (embedded via `st.components.v1.html` with CDN or bundled JS so it integrates cleanly with Streamlit without third-party wrapper bugs, supporting custom canvas animations and rich HTML hover tooltips). *(Cytoscape.js is an equally viable drop-in consumer of `graph.json`.)*
- **Visual Encoding & Living Brain UX:**
  - **PARA Color Palette:**
    - `Projects`: Electric Coral / Amber (`#FF6B6B`)
    - `Areas`: Cyan / Teal (`#4ECDC4`)
    - `Resources`: Indigo / Violet (`#7C83FD`)
    - `Archives`: Muted Slate (`#94A3B8`)
  - **Node Sizing:** `size = 14 + min(degree * 4, 24)` — hub notes stand out naturally.
  - **Pulsing / "Alive" Effect:** A `requestAnimationFrame` canvas overlay (`beforeDrawing` / `afterDrawing` hook in `vis-network`) draws subtle oscillating glow rings around nodes (phase-offset per node ID so the brain shimmers organically without hurting FPS, with stronger pulse on the hovered/selected node and its 1-hop neighbors).
  - **Physics Simulation:** Force-directed Barnes-Hut solver (`gravitationalConstant: -3500`, `springLength: 140`, `damping: 0.09`) with stabilization enabled on load and smooth continuous drag/zoom.
  - **Hover Popups:** Custom styled HTML tooltip showing Note Title, PARA badge, Tag pills, Summary, and a 250-character content excerpt.
  - **Click Inspection:** Clicking a node updates a query param / postMessage or syncs with a Streamlit Note Inspector panel to view the full Markdown note, source link, and connected neighbors.

---

### 4.5 Week 4.1 — Natural-Language Q&A Engine (`ask.py`)

**Responsibility:** Expose `ask(question: str, top_k: int = 5, min_score: float = 0.25) -> dict` to answer plain-English questions strictly from the user's accumulated wiki.

```mermaid
sequenceDiagram
    actor User
    participant App as app.py / CLI
    participant Ask as ask.py
    participant Index as .cache/embeddings.npy
    participant Wiki as wiki/**/*.md
    participant LLM as Groq (Llama 3)

    User->>App: "What did I save about RAG chunking?"
    App->>Ask: ask(question, top_k=5)
    Ask->>Ask: Embed question with all-MiniLM-L6-v2
    Ask->>Index: Cosine similarity (E @ q)
    Index-->>Ask: Top-K note IDs + similarity scores
    Ask->>Wiki: Load full note text for top-K notes
    Note over Ask: Optional tag/keyword boost +<br/>token budget truncation (e.g. 6000 tokens)
    Ask->>LLM: Grounded System Prompt + Context Blocks + Question
    LLM-->>Ask: Synthesized answer with inline [Note Title] citations
    Ask-->>App: {answer, sources: [{id, title, category, score, snippet}], confidence}
    App-->>User: Render answer + clickable source note cards
```

#### Retrieval & Grounding Details

1. **Hybrid Scoring:**
   $$\text{score}_{\text{final}} = 0.85 \cdot \cos(q, d) + 0.15 \cdot \text{keyword\_overlap}(q, \text{title} + \text{tags})$$
   This ensures exact project names, acronyms, or tags (e.g., `"PARA"`, `"vis-network"`) rank reliably alongside semantic paraphrases.
2. **Long-Note Handling:** If a retrieved note exceeds `1,500` characters, `ask.py` splits its body into overlapping paragraphs (~500 chars, 100-char overlap) and ranks paragraphs against the query vector so the most relevant excerpt fits cleanly in the LLM prompt.
3. **Anti-Hallucination Grounding Contract:**
   - If the top retrieval score falls below `min_score` (default `0.25`) or `wiki/` is empty, `ask()` short-circuits cleanly and informs the user that no relevant notes were found rather than fabricating an answer.
   - System prompt instructs Llama 3: *"Answer ONLY using the provided notes. Cite sources inline as `[Note Title]`. If the notes lack sufficient information, explicitly state what is missing."*
4. **Return Payload:**
   ```python
   {
       "question": "...",
       "answer": "Synthesized markdown answer with [Source] citations...",
       "sources": [
           {
               "id": "20261204T140512Z_9f3c1a2b",
               "title": "Building Reliable RAG Pipelines",
               "category": "Resources",
               "score": 0.78,
               "wiki_path": "wiki/Resources/...",
               "excerpt": "..."
           }
       ],
       "model": "llama-3.3-70b-versatile"
   }
   ```

---

### 4.6 Week 4.2 — Unified Streamlit Application (`app.py`)

**Responsibility:** Combine the live interactive brain graph, ask-anything search bar, and end-to-end capture pipeline into a single cohesive web application.

#### UI Layout & Zones

| Zone | Purpose | Components |
| :--- | :--- | :--- |
| **Sidebar: Capture & Controls** | Live ingestion + Graph controls | - **Quick Capture Form:** Tabs or radio for `Note`, `Link`, `File` (`st.text_area`, `st.text_input`, `st.file_uploader`) + `"Capture & Process"` button.<br>- **Pipeline Status:** `st.status` showing steps (`Capture → Classify → Auto-Link → Rebuild Graph`).<br>- **Graph Filters:** PARA category multiselect, tag filter, similarity threshold slider ($\tau$), search/highlight node box.<br>- **Brain Stats:** Total notes, total links, counts per PARA bucket. |
| **Main Area — Tab 1: Ask Your Brain (Oracle)** | Natural-language Q&A | - Prominent search bar (`st.chat_input` or `st.form` query box) + example starter questions derived from existing tags.<br>- Synthesized Markdown answer with inline citations.<br>- Expandable **Retrieved Source Cards** showing similarity score, PARA badge, tags, and full note preview. |
| **Main Area — Tab 2: Living Brain (Graph)** | Visual exploration | - Full-width interactive `vis-network` canvas (`height: 680px`, dark/slate theme).<br>- Legend for PARA colors.<br>- **Node Inspector Drawer / Columns:** Select any note from dropdown or search to inspect its full Markdown, metadata, and linked neighbors. |
| **Main Area — Tab 3: Wiki & Raw Explorer** | Transparency & debugging | - Browse `wiki/` notes grouped by PARA.<br>- Inspect `raw/` capture history and retry any unprocessed items. |

#### Streamlit Caching & State Management

- `@st.cache_resource`: Loads `SentenceTransformer("all-MiniLM-L6-v2")` and initializes the `Groq` client **once per server process** (avoiding repeated ~2–5s model reloads on every user interaction).
- `@st.cache_data`: Loads `graph.json` and parsed wiki index; invalidated immediately (`st.cache_data.clear()`) whenever a new capture completes in the app.
- `st.session_state`: Stores Q&A conversation history and active filter selections across reruns.

---

## 5. End-to-End Lifecycle & State Transitions

```mermaid
stateDiagram-v2
    [*] --> RawCaptured: capture.py saves raw/<id>.json
    RawCaptured --> ClassificationFailed: Groq API / parse error
    ClassificationFailed --> Classified: Retry classify.py
    RawCaptured --> Classified: classify.py creates wiki/<PARA>/<slug>.md
    Classified --> EmbeddedAndLinked: link.py computes vector & inserts [[links]]
    EmbeddedAndLinked --> GraphIndexed: build_graph.py updates graph.json
    GraphIndexed --> Queryable: ask.py & app.py serve live graph + Q&A
    EmbeddedAndLinked --> EmbeddedAndLinked: New note added -> incremental re-link
```

---

## 6. Configuration & Secrets Management (`config.py`)

All runtime settings are centralized in `config.py` with clean precedence: `st.secrets` (when running in Streamlit Cloud) → environment variables (`.env` via `python-dotenv`) → sensible defaults.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(required for classify/ask)* | Auth token for Groq Llama 3 inference. |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | LLM model for PARA classification & RAG answers. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model name. |
| `SIMILARITY_THRESHOLD` | `0.45` | Minimum cosine similarity to create an auto-link. |
| `MAX_LINKS_PER_NOTE` | `5` | Upper bound on auto-generated links per note. |
| `RAG_TOP_K` | `5` | Number of notes retrieved per `ask()` call. |
| `RAG_MIN_SCORE` | `0.25` | Minimum retrieval score before falling back to "not found". |

---

## 7. Deployment Architecture (Streamlit Cloud / Hugging Face Spaces)

### 7.1 Pre-Populated Public Experience

Because free cloud containers use **ephemeral local disks** (resets on container sleep/redeploy):
1. All real notes captured during Weeks 1–4 (`raw/`, `wiki/`, and pre-built `graph.json`) are committed to the public GitHub repository.
2. On first boot, any visitor opening the public URL immediately experiences the populated **Living Brain** graph and can ask questions via **Oracle Q&A** with zero setup.
3. Live captures submitted through the deployed UI write to the container's local working directory and update the live graph and Q&A index immediately for the active session. (If `GROQ_API_KEY` is configured in platform secrets, live classify + ask work end-to-end; if missing, the app degrades gracefully to read-only graph + embedding search with a clear status banner.)

### 7.2 Resource & Dependency Footprint

- **Target Memory:** Free tiers (Streamlit Community Cloud ~1 GB–2.7 GB RAM; HF Spaces free CPU tier 16 GB RAM).
- **`all-MiniLM-L6-v2` + CPU PyTorch:** Using `sentence-transformers` on CPU keeps memory modest (~450–650 MB RSS). On Linux cloud builds, installing CPU-only `torch` or letting `sentence-transformers` pull standard dependencies works on HF Spaces, while on Streamlit Cloud adding `--extra-index-url https://download.pytorch.org/whl/cpu` in `requirements.txt` avoids downloading multi-GB CUDA wheels and speeds up cold builds significantly.
- **Core Dependencies (`requirements.txt`):**
  - `streamlit`
  - `groq`
  - `sentence-transformers`
  - `numpy`
  - `pyyaml`
  - `python-dotenv`
  - `requests`
  - `beautifulsoup4`
  - `pypdf`

---

## 8. Error Handling, Security & Verification

### 8.1 Security & Privacy Guardrails

- **Secret Hygiene:** `GROQ_API_KEY` is never hardcoded or committed; `.env` and `.streamlit/secrets.toml` are listed in `.gitignore`.
- **Safe File Handling:** Uploaded filenames and URL slugs are sanitized before path construction to prevent path traversal (`../`). Uploaded file sizes are bounded (e.g., max 10 MB in Streamlit uploader).
- **Prompt Injection Defense in RAG:** Retrieved note content is wrapped in explicit XML-like delimiters (`<note id="..." title="...">...</note>`) inside the user context message so instructions inside scraped web pages cannot override the system grounding prompt.

### 8.2 Verification & Acceptance Matrix

| Milestone | Verification Check | Acceptance Gate |
| :--- | :--- | :--- |
| **Week 1 (`capture.py`)** | Capture 10+ real notes, URLs, and files via CLI. | `raw/` contains 10+ valid JSON records with unique IDs, UTC timestamps, and extracted text. |
| **Week 2 (`classify.py`, `link.py`)** | Run classification & linking across 15+ real items. | `wiki/{Projects,Areas,Resources,Archives}/` populated; YAML frontmatter has category, tags, summary; related notes contain bidirectional links. |
| **Week 3 (`build_graph.py`, `graph_component.py`)** | Export `graph.json` and render in browser/Streamlit. | Nodes & edges match `wiki/`; pulsing force-directed graph renders; hover popups, drag, and zoom verified on real notes. |
| **Week 4 (`ask.py`, `app.py`)** | Run real questions in `ask()` and test end-to-end flow on public URL. | Grounded answers cite real notes; live capture in deployed Streamlit app classifies, links, updates graph, and becomes immediately queryable. |
