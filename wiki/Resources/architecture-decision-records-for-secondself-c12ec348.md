---
id: 20261204T144729Z_c12ec348
title: Architecture Decision Records for SecondSelf
category: Resources
tags:
- architecture-decisions
- secondself
- pkm
- design-docs
summary: The ADRs capture SecondSelf’s core architectural choices—local‑first storage,
  NumPy vector cache, CPU embeddings, Groq Llama models, and Git‑committed baseline—detailing
  trade‑offs, impacts, and revisit triggers.
source_type: file
source_origin: DOCS/DECISIONS.MD
created_at: '2026-12-04T14:47:29.057366+00:00'
updated_at: '2026-12-05T11:56:05.786996+00:00'
links:
- target_id: 20261204T144728Z_ad3e6b2b
  target_title: SecondSelf Architecture Specification
  score: 0.684
- target_id: 20261204T150938Z_1b3b6f64
  target_title: SecondSelf Implementation Plan
  score: 0.601
- target_id: 20261204T144732Z_89c96f7e
  target_title: SecondSelf Week 1 Sprint
  score: 0.517
- target_id: 20261204T150937Z_a843d045
  target_title: Engineering Conventions Reference
  score: 0.501
- target_id: 20261205T103917Z_8c2891f6
  target_title: SecondSelf Launch Preparation Checklist
  score: 0.461
---

# Architecture Decision Records for SecondSelf

> **Summary:** The ADRs capture SecondSelf’s core architectural choices—local‑first storage, NumPy vector cache, CPU embeddings, Groq Llama models, and Git‑committed baseline—detailing trade‑offs, impacts, and revisit triggers.  
> **Source:** DOCS/DECISIONS.MD

## Content
# Architecture Decision Records (ADRs): SecondSelf

> **Reference Documents:**  
> - [PROBLEM_STATEMENT.md](file:///d:/New%20folder%20(2)/DOCS/PROBLEM_STATEMENT.md)  
> - [ARCHITECTURE.MD](file:///d:/New%20folder%20(2)/DOCS/ARCHITECTURE.MD)  
> - [IMPLEMENTATION_PLAN.MD](file:///d:/New%20folder%20(2)/DOCS/IMPLEMENTATION_PLAN.MD)  
> - [CONVENTIONS.MD](file:///d:/New%20folder%20(2)/DOCS/CONVENTIONS.MD)  
> - [EDGECASES.MD](file:///d:/New%20folder%20(2)/DOCS/EDGECASES.MD)  
> - [EVALS.MD](file:///d:/New%20folder%20(2)/DOCS/EVALS.MD)  
> **Purpose:** Record the key architectural, algorithmic, and deployment decisions behind SecondSelf, including alternatives rejected, trade-offs accepted, and conditions that would trigger a revisit.

---

## Decision Index

| ADR | Decision | Status | Primary Impacted Modules |
| :--- | :--- | :--- | :--- |
| **ADR-001** | Local-first JSON + YAML-frontmatter Markdown over database server | Accepted | `capture.py`, `classify.py`, `link.py` |
| **ADR-002** | Two-file NumPy + JSON vector cache over dedicated vector DB | Accepted | `link.py`, `ask.py`, `.cache/` |
| **ADR-003** | Local CPU `all-MiniLM-L6-v2` embeddings over hosted embedding APIs | Accepted | `link.py`, `ask.py`, `requirements.txt` |
| **ADR-004** | Groq Llama 3 (`70B` primary + `8B` fallback) with JSON mode | Accepted | `classify.py`, `ask.py`, `config.py` |
| **ADR-005** | Sortable UTC IDs (`<ts>_<8hex>`) & collision-proof `<slug>-<8hex>.md` | Accepted | `capture.py`, `classify.py` |
| **ADR-006** | Symmetrized Top-$K$ linking ($\tau=0.45$, $K=5$) & idempotent section writes | Accepted | `link.py`, `build_graph.py` |
| **ADR-007** | Custom `vis-network` HTML/JS via `st.components.v1.html` over wrapper packages | Accepted | `graph_component.py`, `app.py` |
| **ADR-008** | Hybrid retrieval (`0.85/0.15`), chunking, & XML `<note>` prompt isolation | Accepted | `ask.py` |
| **ADR-009** | Streamlit-free backend modules + explicit cache invalidation in `app.py` | Accepted | All backend `.py`, `app.py`, `config.py` |
| **ADR-010** | Git-committed real baseline dataset for ephemeral free cloud hosting | Accepted | `raw/`, `wiki/`, `graph.json`, `app.py` |

---

## ADR-001: Local-First Plain-Text Storage (`raw/*.json` + `wiki/<PARA>/*.md`)

- **Context:** SecondSelf needs to store heterogeneous raw captures (notes, URLs, PDFs/files) and organized PARA notes across Weeks 1–4, inspectable by the user and deployable to a free public URL.
- **Decision:** Store raw captures as immutable JSON files in `raw/` (with binary attachments in `raw/assets/`) and organized notes as Markdown files with `pyyaml`-managed YAML frontmatter inside `wiki/{Projects,Areas,Resources,Archives}/`.
- **Alternatives Considered:**
  1. *SQLite / Postgres:* Harder for users to browse, edit manually, or inspect week-by-week outputs as human-readable notes.
  2. *Cloud Object Store (S3/Firestore):* Adds credentials, billing setup, and latency overhead unnecessary for a personal PKM tool.
- **Consequences & Trade-offs:**
  - (+) Zero DB provisioning; full Git history; human-editable notes; works identically locally and on cloud containers.
  - (-) Requires disciplined UTF-8 file handling (`CONVENTIONS.MD`), path sanitization (`CAP-11`), and leading-block YAML parsing (`CLS-05`).
- **Revisit Trigger:** Personal knowledge base grows beyond `~10,000` notes or requires multi-user concurrent writes.

---

## ADR-002: Two-File NumPy + JSON Vector Index (`.cache/embeddings.npy` + `embeddings_meta.json`)

- **Context:** `link.py` (Week 2) and `ask.py` (Week 4) both need fast cosine similarity search over all wiki notes without adding heavy runtime dependencies on Windows or free cloud tiers.
- **Decision:** Store L2-normalized `float32` embeddings in `.cache/embeddings.npy` paired with ordered note metadata and content hashes in `.cache/embeddings_meta.json`. Rebuild incrementally via `text_hash` comparison.
- **Alternatives Considered:**
  1. *ChromaDB / Qdrant / Milvus:* Heavy dependency trees, background daemon/locking quirks on Windows, and unnecessary RAM footprint on free Streamlit Cloud.
  2. *FAISS:* Prebuilt wheel compatibility issues across Python/Windows/Linux versions.
- **Consequences & Trade-offs:**
  - (+) Exact cosine similarity via `embeddings @ q` in `<1 ms` for thousands of notes; atomic rebuild on cache corruption (`LNK-02`); `.cache/` stays gitignored and regenerates cleanly from `wiki/`.
  - (-) Linear scan in memory—not suitable for millions of documents.
- **Revisit Trigger:** Note count exceeds `~50,000` or chunk-level persistent indexing becomes necessary.

---

## ADR-003: Local CPU Embeddings (`sentence-transformers/all-MiniLM-L6-v2`)

- **Context:** Auto-linking and semantic search require vector embeddings that are free, fast, and consistent across local CLI runs and public cloud deployment.
- **Decision:** Use `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, `normalize_embeddings=True`) running on CPU, with CPU-only PyTorch wheels specified in `requirements.txt` for cloud builds.
- **Alternatives Considered:**
  1. *OpenAI / Cohere Embedding APIs:* Paid keys, network latency on every batch run, and vendor lock-in.
  2. *Larger local models (`bge-large`, `e5-large`):* >1.3 GB weights exceed free Streamlit Cloud memory/startup budgets.
- **Consequences & Trade-offs:**
  - (+) Zero API cost, deterministic embeddings, ~90 MB model footprint, ~450–650 MB total RSS in cloud containers.
  - (-) 10–20s initial download on first cold boot (`APP-03`), mitigated by `@st.cache_resource` and a startup spinner.
- **Revisit Trigger:** Significant multilingual capture volume where `all-MiniLM-L6-v2` (English-focused) underperforms; swap to a lightweight multilingual MiniLM model via `config.py`.

---

## ADR-004: Groq Llama 3 (`llama-3.3-70b-versatile` + `llama-3.1-8b-instant` Fallback) in JSON Mode

- **Context:** `classify.py` needs structured PARA categorization/tags/summaries and `ask.py` needs low-latency answer synthesis at zero cost.
- **Decision:** Standardize on Groq API using `llama-3.3-70b-versatile` as default, JSON mode (`response_format={"type": "json_object"}`) for classification, exponential backoff retries (`3x`), and optional fallback to `llama-3.1-8b-instant` on rate limits (`CLS-01`).
- **Alternatives Considered:**
  1. *Local Ollama:* Cannot run inside free Streamlit Cloud / HF Spaces CPU containers for the public URL requirement.
  2. *Unstructured text parsing from LLM:* Fragile regex extraction prone to format drift.
- **Consequences & Trade-offs:**
  - (+) Sub-second inference, free tier availability, reliable JSON parsing with deterministic `Resources` + `["unclassified"]` fallback (`CLS-02`).
  - (-) Requires `GROQ_API_KEY` in environment/secrets; mitigated by graceful read-only/graph-only degradation when missing (`CFG-01`).
- **Revisit Trigger:** Groq deprecates model IDs or changes free-tier quotas (isolated to `config.py`).

---

## ADR-005: Sortable Capture IDs (`<YYYYMMDDTHHMMSSZ>_<8hex>`) & Collision-Proof Wiki Slugs

- **Context:** Captures arrive across time from notes, links, and files; titles generated by AI can collide or contain unsafe Windows/Linux filename characters.
- **Decision:** Assign every capture an ID formatted `YYYYMMDDTHHMMSSZ_<8hex>`, and name wiki files `<kebab-slug>-<8hex>.md` inside `wiki/<Category>/`.
- **Alternatives Considered:**
  1. *Title-only filenames (`my-note.md`):* Overwrites existing notes on duplicate titles and breaks references if renamed.
  2. *Pure UUIDv4 filenames:* Unreadable when browsing `raw/` or `wiki/` folders manually.
- **Consequences & Trade-offs:**
  - (+) Human-readable filenames, chronological sorting in `raw/`, zero filename collisions even with empty/emoji LLM titles (`CLS-04`), and direct 1:1 traceability between `raw/` and `wiki/`.
  - (-) Slightly longer filenames; mitigated by capping `<slug>` at `50` characters.
- **Revisit Trigger:** None expected; contract is stable across all modules.

---

## ADR-006: Symmetrized Top-$K$ Auto-Linking (`τ = 0.45`, `K = 5`) & Idempotent Section Rewrites

- **Context:** Naive all-pairs thresholding creates dense "hairball" graphs on related topics, while overwriting entire Markdown files destroys manual user edits.
- **Decision:** Select at most top `K = 5` neighbors per note above `SIMILARITY_THRESHOLD = 0.45`, symmetrize links (`A ↔ B`), deduplicate undirected edges in `build_graph.py` via canonical `min(a,b)__max(a,b)` IDs, and rewrite only YAML `links`/`updated_at` plus the `## Related Notes` footer section.
- **Alternatives Considered:**
  1. *Unbounded threshold-only linking:* Produces unreadable graphs once a cluster reaches 10+ notes.
  2. *Full-file regeneration in `link.py`:* Destroys manual `[[wikilinks]]` or annotations added by the user.
- **Consequences & Trade-offs:**
  - (+) Clean, readable Living Brain graph (`1.5–4.5` average degree target in `EVALS.MD`), 100% idempotent re-runs (`LNK-04`), and consistent edge counts between `wiki/` and `graph.json`.
  - (-) A very central hub note may hold >5 edges after symmetrization from incoming neighbors (`LNK-05`), which is desirable for hub visualization.
- **Revisit Trigger:** Tunable per-user via `SIMILARITY_THRESHOLD` env var and live Streamlit slider without code changes.

---

## ADR-007: Self-Contained `vis-network` Component via `st.components.v1.html`

- **Context:** Week 3 requires a live, interactive, hoverable force-directed graph with pulsing nodes, drag, and zoom, later embedded inside Streamlit (`app.py`).
- **Decision:** Build `graph_component.py` to generate self-contained HTML/JS using `vis-network` rendered via `st.components.v1.html`, with a `requestAnimationFrame` canvas halo animation, PARA color encoding, degree-based node sizing, and HTML-escaped tooltips.
- **Alternatives Considered:**
  1. *`streamlit-agraph` / `pyvis` default wrappers:* Limited customization for pulsing canvas animations, frequent breaking changes across Streamlit releases, and awkward tooltip styling.
  2. *Static `matplotlib`/`networkx` plots:* Fails Week 3 interactivity requirements (hover, drag, zoom).
- **Consequences & Trade-offs:**
  - (+) Smooth 60fps canvas physics and pulsing halos, works identically as a standalone HTML preview (Week 3) and embedded in Streamlit (Week 4), strict XSS escaping (`GRP-03`).
  - (-) Relies on CDN access for `vis-network` JS unless bundled inline (`GRP-06`); clicking a node updates an in-canvas detail card while Streamlit's Note Inspector uses a synced selector.
- **Revisit Trigger:** Need two-way JS-to-Python event streaming (upgrade to a custom Streamlit Component v2 if required).

---

## ADR-008: Hybrid Retrieval (`0.85/0.15`), Paragraph Chunking & XML `<note>` Grounding in `ask.py`

- **Context:** Pure dense embedding search can miss exact project names or acronyms, long PDFs can blow LLM context limits, and scraped web content can contain prompt-injection text.
- **Decision:** Score candidates with `0.85 * cosine + 0.15 * keyword_overlap`, chunk notes `> 1,500` chars into ~500-char overlapping paragraphs within a `6,000`-token budget, wrap retrieved excerpts in `<note id="..." title="..." category="...">...</note>` tags, and short-circuit without calling Groq when top score `< RAG_MIN_SCORE` (`0.25`).
- **Alternatives Considered:**
  1. *Dense-only full-note stuffing:* Fails on exact keywords (`ASK-05`) and hits 400 token-limit errors on multi-page PDFs (`ASK-03`).
  2. *Calling LLM even with low retrieval scores:* Encourages hallucinated general-knowledge answers unrelated to user notes.
- **Consequences & Trade-offs:**
  - (+) High Recall@5 (`>= 85%` target), strong prompt-injection isolation (`ASK-04`), honest refusal on out-of-scope queries (`ASK-02`), and verifiable `[Note Title]` citations.
  - (-) Two-stage scoring adds minimal (~1–2 ms) CPU overhead per query.
- **Revisit Trigger:** If PDF volume grows heavily, pre-chunk paragraphs directly into `.cache/` rather than chunking top-K notes on the fly.

---

## ADR-009: Decoupled Backend Modules & Explicit Cache Invalidation in `app.py`

- **Context:** Modules are developed and tested via CLI across Weeks 1–3 before being unified into `app.py` in Week 4.
- **Decision:** Keep `capture.py`, `classify.py`, `link.py`, `build_graph.py`, and `ask.py` completely free of `streamlit` imports; isolate `st.secrets` lookup inside a guarded helper in `config.py`; manage `SentenceTransformer`/`Groq` with `@st.cache_resource` and `graph.json`/wiki data with `@st.cache_data`, explicitly calling `st.cache_data.clear()` after any UI mutation.
- **Alternatives Considered:**
  1. *Writing pipeline logic directly inside `app.py`:* Breaks CLI ergonomics (`capture.py` one-command capture) and prevents isolated unit/eval testing.
- **Consequences & Trade-offs:**
  - (+) Clean CLI + UI dual usage, fast automated evals, no stale graph state after live in-app capture (`APP-01`).
  - (-) Requires passing optional pre-loaded `model` / `client` instances into `link_notes()` and `ask()` so `app.py` reuses `@st.cache_resource` singletons instead of reloading weights.
- **Revisit Trigger:** None; standard clean architecture boundary.

---

## ADR-010: Git-Committed Real Baseline Dataset for Free Cloud Deployment

- **Context:** Streamlit Community Cloud and Hugging Face Spaces free tiers run containers with ephemeral local filesystems that wipe runtime writes whenever a container sleeps or restarts.
- **Decision:** Commit the real curated `raw/` (10–15+ items), `wiki/`, and `graph.json` artifacts directly to GitHub while keeping `.cache/` gitignored. Allow live in-app captures to write to the container's local disk for the active session.
- **Alternatives Considered:**
  1. *Empty repo requiring visitors to upload notes first:* Public URL looks broken/empty on first visit, violating the "anyone can open and explore" goal.
  2. *External GitHub API auto-commit on every visitor capture:* Introduces GitHub token security risks and merge conflicts from public visitors.
- **Consequences & Trade-offs:**
  - (+) Public URL immediately showcases a populated, real Living Brain and functional Oracle Q&A on cold boot; live end-to-end capture → graph → ask works within the visitor session (`APP-04`).
  - (-) Visitor captures on the public demo are session/container-ephemeral (documented clearly in `README.md`).
- **Revisit Trigger:** Transitioning from a single-user showcase/PKM app to a multi-user SaaS product (would require auth + persistent cloud DB/storage).

## Related Notes
- [[SecondSelf Architecture Specification]] (`20261204T144728Z_ad3e6b2b`, similarity: `0.68`)
- [[SecondSelf Implementation Plan]] (`20261204T150938Z_1b3b6f64`, similarity: `0.60`)
- [[SecondSelf Week 1 Sprint]] (`20261204T144732Z_89c96f7e`, similarity: `0.52`)
- [[Engineering Conventions Reference]] (`20261204T150937Z_a843d045`, similarity: `0.50`)
- [[SecondSelf Launch Preparation Checklist]] (`20261205T103917Z_8c2891f6`, similarity: `0.46`)
