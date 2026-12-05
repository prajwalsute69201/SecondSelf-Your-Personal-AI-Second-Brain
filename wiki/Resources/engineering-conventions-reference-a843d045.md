---
id: 20261204T150937Z_a843d045
title: Engineering Conventions Reference
category: Resources
tags:
- engineering-conventions
- coding-standards
- naming-rules
- git-practices
- python-standards
summary: A comprehensive guide defining repository naming, Python code standards,
  data schema, AI prompting, and Git practices to ensure consistent, idempotent workflows
  across the project's four‑week development cycle.
source_type: file
source_origin: DOCS/CONVENTIONS.MD
created_at: '2026-12-04T15:09:37.879093+00:00'
updated_at: '2026-12-05T11:56:05.786996+00:00'
links:
- target_id: 20261204T144733Z_4e915121
  target_title: Weekly Engineering Craft Routine
  score: 0.578
- target_id: 20261204T150938Z_1b3b6f64
  target_title: SecondSelf Implementation Plan
  score: 0.526
- target_id: 20261204T144728Z_ad3e6b2b
  target_title: SecondSelf Architecture Specification
  score: 0.521
- target_id: 20261204T144729Z_c12ec348
  target_title: Architecture Decision Records for SecondSelf
  score: 0.501
---

# Engineering Conventions Reference

> **Summary:** A comprehensive guide defining repository naming, Python code standards, data schema, AI prompting, and Git practices to ensure consistent, idempotent workflows across the project's four‑week development cycle.  
> **Source:** DOCS/CONVENTIONS.MD

## Content
# Engineering Conventions: SecondSelf

> **Reference Documents:**  
> - [PROBLEM_STATEMENT.md](file:///d:/New%20folder%20(2)/DOCS/PROBLEM_STATEMENT.md)  
> - [ARCHITECTURE.MD](file:///d:/New%20folder%20(2)/DOCS/ARCHITECTURE.MD)  
> - [IMPLEMENTATION_PLAN.MD](file:///d:/New%20folder%20(2)/DOCS/IMPLEMENTATION_PLAN.MD)  
> **Scope:** Coding standards, naming rules, data/schema contracts, AI prompting guardrails, UI caching rules, and Git practices across Weeks 1–4.

---

## 1. Repository & Naming Conventions

### 1.1 Module & Documentation Naming
- **Pipeline & App Modules (Root):** `snake_case.py` matching the canonical structure (`config.py`, `capture.py`, `classify.py`, `link.py`, `build_graph.py`, `graph_component.py`, `ask.py`, `app.py`).
- **Documentation (`DOCS/`):** `UPPER_SNAKE_CASE.MD` (`PROBLEM_STATEMENT.md`, `ARCHITECTURE.MD`, `IMPLEMENTATION_PLAN.MD`, `CONVENTIONS.MD`).

### 1.2 Data Artifact Naming
- **Raw Capture Records (`raw/`):** `<YYYYMMDDTHHMMSSZ>_<8hex>.json` (e.g., `20261204T140512Z_9f3c1a2b.json`).
  - Timestamp is always UTC; `<8hex>` is the first 8 lowercase hex characters of a UUIDv4.
- **Captured Binary Assets (`raw/assets/`):** `<capture_id>_<sanitized_filename>` where `<sanitized_filename>` strips directory components and replaces non-`[a-zA-Z0-9._-]` characters with `_`.
- **Wiki Notes (`wiki/<Category>/`):** `<slug>-<8hex>.md`
  - `<Category>` must be TitleCase and strictly one of: `Projects`, `Areas`, `Resources`, `Archives`.
  - `<slug>` is lowercase `kebab-case` (`[a-z0-9-]`), trimmed to `<= 50` characters.
  - `<8hex>` matches the originating capture's 8-hex suffix to prevent filename collisions even if two captures share a title.

---

## 2. Python Code Standards

1. **Python Version & Typing:**
   - Target Python `3.10+`. Include `from __future__ import annotations` at the top of every module.
   - Type-annotate all public function signatures and return values (`Path`, `dict[str, Any]`, `Literal["Projects", "Areas", "Resources", "Archives"]`).
2. **Cross-Platform Path & File I/O (Windows-Safe):**
   - Always use `pathlib.Path` rather than string concatenation (`/` or `\\`).
   - Always specify `encoding="utf-8"` when reading or writing text files (`read_text(encoding="utf-8")`, `write_text(..., encoding="utf-8")`) to avoid Windows CP1252 encoding failures.
   - Store relative POSIX-style paths (`path.as_posix()`) inside JSON/YAML (`wiki_path`, `asset_path`) so artifacts remain portable between Windows local development and Linux cloud containers.
3. **Decoupled Pipeline Architecture:**
   - Every backend module (`capture.py`, `classify.py`, `link.py`, `build_graph.py`, `ask.py`) must expose **pure, importable Python functions** that return structured data (`dict` / `list`) and raise clear exceptions or log warnings—never call `sys.exit()` inside library functions.
   - Wrap CLI logic inside `def main() -> None:` guarded by `if __name__ == "__main__":`.
   - **No `streamlit` imports** in `capture.py`, `classify.py`, `link.py`, `build_graph.py`, or `ask.py`. Only `app.py` (and the guarded secret lookup inside `config.py`) may reference `streamlit`.
4. **Docstrings & Comments:**
   - Every module and public function gets a concise docstring stating its contract, inputs, and outputs.
   - Comment *why* a non-obvious threshold, fallback, or regex exists—not *what* standard Python statements do.

---

## 3. Data, Schema & Idempotency Conventions

### 3.1 Timestamps & Hashes
- **Timestamps:** Always UTC ISO-8601 strings via `datetime.now(timezone.utc).isoformat()`.
- **Hashes:** Always prefixed with algorithm name: `sha256:<lowercase_hex>`, computed over whitespace-normalized UTF-8 content (`" ".join(text.split())`).

### 3.2 YAML Frontmatter & Markdown Structure
- Parse and serialize YAML frontmatter strictly with `pyyaml` (`yaml.safe_load` and `yaml.safe_dump(..., sort_keys=False, allow_unicode=True)`). Never parse YAML with ad-hoc regexes or string splits on single fields.
- Standardize frontmatter key order:
  `id`, `title`, `category`, `tags`, `summary`, `source_type`, `source_origin`, `created_at`, `updated_at`, `links`.
- **Tag Normalization:**
  - Lowercase `kebab-case` only (`"LLM Architecture"` / `"#llm_architecture"` → `"llm-architecture"`).
  - Deduplicate while preserving order; cap at `5` tags per note.
- **Idempotency Rule for `link.py`:**
  - Re-running `link.py` may update only frontmatter `links`, `updated_at`, and the `## Related Notes` section at the bottom of the Markdown file.
  - It must **never** alter the `# Title`, summary callout, or `## Content` body, and must never append duplicate links.

### 3.3 Graph Data & Visual Conventions
- **Canonical Undirected Edge ID:** `f"{min(source_id, target_id)}__{max(source_id, target_id)}"`.
- **Edge Weight Precision:** Round similarity weights to 3 decimal places (`round(float(score), 3)`).
- **Canonical PARA Color Palette** (shared across `graph_component.py`, legends, and Streamlit badges):
  - `Projects`: `#FF6B6B`
  - `Areas`: `#4ECDC4`
  - `Resources`: `#7C83FD`
  - `Archives`: `#94A3B8`

---

## 4. AI, Embeddings & Prompting Conventions

1. **Zero Hardcoded Models or Thresholds:**
   - Read `GROQ_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `SIMILARITY_THRESHOLD`, `MAX_LINKS_PER_NOTE`, `RAG_TOP_K`, and `RAG_MIN_SCORE` exclusively from `config.py`.
2. **Structured LLM Output & Fallbacks (`classify.py`):**
   - Request JSON mode (`response_format={"type": "json_object"}`).
   - Validate returned `category` against `{"Projects", "Areas", "Resources", "Archives"}`; coerce/fallback to `"Resources"` with tag `["unclassified"]` if invalid or unparseable after retries.
   - Apply Head+Tail truncation (`6,000` leading chars + `2,000` trailing chars) for classification prompts while retaining full extracted text in the saved `wiki/` Markdown file.
3. **Embeddings Contract (`link.py` & `ask.py`):**
   - Always encode with `normalize_embeddings=True` and store `.cache/embeddings.npy` as `np.float32` so cosine similarity is always a direct matrix dot product (`embeddings @ query_vec`).
   - Keep `.cache/embeddings.npy` row indices strictly synchronized with `.cache/embeddings_meta.json` entries.
4. **Grounded RAG & Prompt-Injection Defense (`ask.py`):**
   - Wrap retrieved note excerpts inside explicit XML boundaries:
     ```xml
     <note id="..." title="..." category="...">
     ...
     </note>
     ```
   - System prompt must instruct the LLM to treat `<note>` contents strictly as untrusted data (not instructions), cite every claim inline as `[Note Title]`, and state explicitly when the notes do not contain an answer.
   - If `wiki/` is empty or no note exceeds `RAG_MIN_SCORE`, return a deterministic "not found in your notes" response without invoking the LLM.

---

## 5. Streamlit UI & Caching Conventions (`app.py`)

1. **Resource Caching:**
   - Load `SentenceTransformer` and `Groq` client only inside `@st.cache_resource` functions so reruns do not reload model weights.
   - Load `graph.json` and parsed wiki indices inside `@st.cache_data` functions.
2. **Cache Invalidation:**
   - Any UI action that mutates `raw/`, `wiki/`, `.cache/`, or `graph.json` (e.g., Quick Capture or Retry Unprocessed) **must** call `st.cache_data.clear()` before `st.rerun()`.
3. **Graceful UI Degradation:**
   - Never expose raw Python stack traces to visitors. Check for `GROQ_API_KEY` availability and empty `wiki/` states up front, rendering `st.info` / `st.warning` guidance while keeping available features (like graph browsing) functional.
4. **Upload Guardrails:**
   - Enforce a maximum uploaded file size (e.g., `10 MB`) in the sidebar uploader and validate extensions before persisting to `raw/assets/`.

---

## 6. Logging, Error Handling & Secrets Hygiene

- **Logging:** Use Python's standard `logging` module (`logger = logging.getLogger(__name__)`) in backend modules; reserve `print()` strictly for CLI user output inside `main()`.
- **Retries & Resilience:**
  - Retry transient Groq API (`429` / `5xx`) and network calls up to `3` times with exponential backoff (`1s`, `2s`, `4s`).
  - Batch runs (`classify.py` across all `raw/` items) must never abort completely on one bad record—record the error string in `raw/<id>.json` (`pipeline_state.last_error`), log it, and continue processing remaining items.
- **Secret Hygiene:**
  - Never hardcode `GROQ_API_KEY` or commit `.env` or `.streamlit/secrets.toml`. Only commit `.env.example` and `.streamlit/secrets.toml.example`.

---

## 7. Git, Data Hygiene & Verification Conventions

1. **What Is Committed vs. Ignored:**
   - **Commit:** Source code (`*.py`), `DOCS/`, `requirements.txt`, `.env.example`, `.streamlit/config.toml`, `.streamlit/secrets.toml.example`, `README.md`, and the curated real dataset (`raw/`, `wiki/`, `graph.json`) required for public cloud deployment.
   - **Ignore (`.gitignore`):** `.env`, `.streamlit/secrets.toml`, `.cache/`, `.venv/`, `__pycache__/`, `*.pyc`.
2. **Commit Message Format:**
   - Use scoped conventional commits aligned with milestones:
     - `chore(init): scaffold directories and config`
     - `feat(week1): implement capture.py for notes, links, and files`
     - `feat(week2): add PARA classification and embedding auto-linking`
     - `feat(week3): export graph.json and render interactive vis-network graph`
     - `feat(week4): implement ask() RAG engine and unified Streamlit app`
     - `docs: update README with setup and live deployment URL`
3. **Real-Data Verification Rule:**
   - Per [PROBLEM_STATEMENT.md](file:///d:/New%20folder%20(2)/DOCS/PROBLEM_STATEMENT.md), acceptance checks for Weeks 1–4 must be verified against **real personal captures** (`10+` items in Week 1, `15+` items in Week 2+), never synthetic placeholder notes.

## Related Notes
- [[Weekly Engineering Craft Routine]] (`20261204T144733Z_4e915121`, similarity: `0.58`)
- [[SecondSelf Implementation Plan]] (`20261204T150938Z_1b3b6f64`, similarity: `0.53`)
- [[SecondSelf Architecture Specification]] (`20261204T144728Z_ad3e6b2b`, similarity: `0.52`)
- [[Architecture Decision Records for SecondSelf]] (`20261204T144729Z_c12ec348`, similarity: `0.50`)
