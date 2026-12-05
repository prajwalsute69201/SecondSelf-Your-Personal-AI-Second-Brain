---
id: 20261204T144728Z_ad3e6b2b
title: SecondSelf Architecture Specification
category: Resources
tags:
- architecture
- pkm
- pipeline
- design
- deployment
summary: Defines the modular, local‑first PKM pipeline, data schemas, weekly milestones,
  and deployment flow for SecondSelf.
source_type: file
source_origin: DOCS/ARCHITECTURE.MD
created_at: '2026-12-04T14:47:28.421346+00:00'
updated_at: '2026-12-05T11:56:05.786996+00:00'
links:
- target_id: 20261204T150938Z_1b3b6f64
  target_title: SecondSelf Implementation Plan
  score: 0.835
- target_id: 20261204T144729Z_c12ec348
  target_title: Architecture Decision Records for SecondSelf
  score: 0.684
- target_id: 20261204T144727Z_83ea4b5e
  target_title: SecondSelf AI Brain Project
  score: 0.562
- target_id: 20261204T150937Z_a843d045
  target_title: Engineering Conventions Reference
  score: 0.521
- target_id: 20261205T103917Z_8c2891f6
  target_title: SecondSelf Launch Preparation Checklist
  score: 0.511
- target_id: 20261204T144732Z_89c96f7e
  target_title: SecondSelf Week 1 Sprint
  score: 0.478
---

# SecondSelf Architecture Specification

> **Summary:** Defines the modular, local‑first PKM pipeline, data schemas, weekly milestones, and deployment flow for SecondSelf.  
> **Source:** DOCS/ARCHITECTURE.MD

## Content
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
- [[SecondSelf Implementation Plan]] (`20261204T150938Z_1b3b6f64`, similarity: `0.83`)
- [[Architecture Decision Records for SecondSelf]] (`20261204T144729Z_c12ec348`, similarity: `0.68`)
- [[SecondSelf AI Brain Project]] (`20261204T144727Z_83ea4b5e`, similarity: `0.56`)
- [[Engineering Conventions Reference]] (`20261204T150937Z_a843d045`, similarity: `0.52`)
- [[SecondSelf Launch Preparation Checklist]] (`20261205T103917Z_8c2891f6`, similarity: `0.51`)
- [[SecondSelf Week 1 Sprint]] (`20261204T144732Z_89c96f7e`, similarity: `0.48`)
