# Evaluation & Quality Assurance Specification: SecondSelf

> **Reference Documents:**  
> - [PROBLEM_STATEMENT.md](file:///d:/New%20folder%20(2)/DOCS/PROBLEM_STATEMENT.md)  
> - [ARCHITECTURE.MD](file:///d:/New%20folder%20(2)/DOCS/ARCHITECTURE.MD)  
> - [IMPLEMENTATION_PLAN.MD](file:///d:/New%20folder%20(2)/DOCS/IMPLEMENTATION_PLAN.MD)  
> - [CONVENTIONS.MD](file:///d:/New%20folder%20(2)/DOCS/CONVENTIONS.MD)  
> - [EDGECASES.MD](file:///d:/New%20folder%20(2)/DOCS/EDGECASES.MD)  
> **Scope:** Automated invariant checks, AI/RAG quality benchmarks, edge-case regression gates, and end-to-end public deployment verification across Weeks 1–4.

---

## 1. Evaluation Philosophy & Scorecard Overview

SecondSelf combines deterministic software pipelines (`capture`, `build_graph`, caching, UI) with probabilistic AI components (Groq Llama 3 classification/synthesis and `all-MiniLM-L6-v2` embeddings). Accordingly, evaluation is split into two layers:

1. **Deterministic Contract & Edge-Case Evals:** Objective pass/fail assertions on file schemas, hashing, idempotency, vector norms, graph invariants, and security escaping.
2. **AI & Retrieval Quality Evals:** Benchmark metrics evaluated against **your real personal dataset** (`10+` captures in Week 1, `15+` captures in Weeks 2–4), never synthetic dummy data.

### Master Release Scorecard

| Milestone | Eval Category | Key Metric | Passing Gate |
| :--- | :--- | :--- | :--- |
| **Week 1 (`capture.py`)** | Schema & Extraction | Valid JSON records + real coverage | `100%` schema pass across `10+` real items (notes, links, files) |
| **Week 2.1 (`classify.py`)** | Structured Output | Valid PARA category, tags, summary | `100%` valid YAML/schema; `0` crashes on malformed LLM output |
| **Week 2.1 (`classify.py`)** | Semantic Filing | Human-judged PARA accuracy | `>= 80%` agreement across `15+` real captures |
| **Week 2.2 (`link.py`)** | Vector Integrity & Idempotency | L2 norm = `1.0`, zero duplicate links | `100%` cache parity; `0` diff on 2nd consecutive run |
| **Week 2.2 (`link.py`)** | Link Relevance | Human-judged Link Precision@K | `>= 80%` of sampled auto-links judged genuinely related |
| **Week 3 (`build_graph.py`)** | Graph Topology | Node/edge parity, zero dangling/self edges | `100%` invariant pass on `graph.json` |
| **Week 3 (`graph_component.py`)** | Visual & Security UX | Render, hover, drag, zoom, XSS safety | All interactions verified in browser; `<script>` escaped |
| **Week 4.1 (`ask.py`)** | Retrieval Quality | Recall@5 on real query set | `>= 85%` gold source note(s) in top 5 |
| **Week 4.1 (`ask.py`)** | Answer Faithfulness | Groundedness & citation accuracy | `100%` cited from retrieved notes; `0` hallucinations on out-of-scope queries |
| **Week 4.2 (`app.py`)** | End-to-End Live Flow | Capture → Graph → Ask at public URL | Live capture appears in graph & answers within 1 session on public URL |

---

## 2. Week 1 Evals — Capture Pipeline (`capture.py`)

### 2.1 Automated Contract Checks
Run against all files in `raw/*.json`:
- **ID Format:** Matches `^\d{8}T\d{6}Z_[0-9a-f]{8}$` and is unique across `raw/`.
- **Timestamp:** `created_at` parses as timezone-aware UTC ISO-8601 (`+00:00`).
- **Required Keys:** `id`, `created_at`, `source_type` (`note | link | file`), `source_origin`, `raw_content`, `extracted_text`, `content_hash`, `pipeline_state`.
- **Content Integrity:** `extracted_text.strip()` is non-empty for all valid captures; `content_hash` starts with `sha256:`.
- **Asset Persistence:** Every `file` capture with non-null `asset_path` points to an existing file under `raw/assets/`.

### 2.2 Edge-Case Regression Tests (Week 1)
| Test Case | Input | Expected Result | Ref |
| :--- | :--- | :--- | :--- |
| **E1-Empty** | `capture("   \n")` | Raises `ValueError`; no file created in `raw/` | `CAP-01` |
| **E1-DirName** | `capture("DOCS")` (note matching folder name) | Detected as `source_type="note"`, not `file` | `CAP-02` |
| **E1-URLInText** | `capture("Read https://example.com later")` | Detected as `source_type="note"` | `CAP-03` |
| **E1-Dedup** | `capture("Same note")` twice without `--force` | Second call skips creation and returns existing ID | `CAP-04` |
| **E1-DeadURL** | `capture("https://nonexistent.invalid/page")` | Saves raw record gracefully with fallback text & `last_error` | `CAP-05` |
| **E1-Traversal** | File upload named `../../evil?.txt` | Stored safely under `raw/assets/<id>_evil_.txt` | `CAP-11` |

### 2.3 Dataset Gate
- `len(list(Path("raw").glob("*.json"))) >= 10` with at least `2` notes, `2` links, and `2` files from real personal material.

---

## 3. Week 2 Evals — Classification & Auto-Linking (`classify.py`, `link.py`)

### 3.1 Classification Evals (`classify.py`)

#### Automated Schema & Consistency Checks
For every Markdown file under `wiki/**/*.md`:
1. File path matches `wiki/(Projects|Areas|Resources|Archives)/[a-z0-9-]+-[0-9a-f]{8}\.md`.
2. Leading YAML frontmatter parses cleanly via `yaml.safe_load` and contains `id`, `title`, `category`, `tags`, `summary`, `created_at`, `updated_at`, `links`.
3. `category` matches the parent folder name (`Projects`, `Areas`, `Resources`, or `Archives`).
4. `tags` is a list of `1..5` unique lowercase `kebab-case` strings (`^[a-z0-9]+(-[a-z0-9]+)*$`).
5. `summary` is a non-empty single sentence (`len <= 300` chars).
6. Originating `raw/<id>.json` has `pipeline_state.classified == True` and `pipeline_state.wiki_path` pointing to the existing file.

#### Human Quality Benchmark (15+ Real Captures)
Review the generated `wiki/` files and score each item (`1` = appropriate PARA bucket & helpful summary/tags, `0` = misfiled or vague):
$$\text{PARA Accuracy} = \frac{\text{Correctly Filed Notes}}{\text{Total Real Notes} (\ge 15)} \ge 0.80$$

#### Classification Edge-Case Checks
- **E2-LongDoc (`CLS-03`):** Classify a `50,000+` character PDF → succeeds without context-length error, and full text remains intact in the `wiki/` file.
- **E2-MalformedLLM (`CLS-02`):** Mock Groq returning invalid JSON / `"Reference"` category → falls back cleanly to `Resources` without crashing batch run.
- **E2-BodyRules (`CLS-05`):** Capture note containing `---` horizontal rules and colons in title (`"RAG: Part 1"`) → YAML frontmatter and body round-trip intact.

### 3.2 Embedding & Auto-Linking Evals (`link.py`)

#### Vector Index & Idempotency Checks
- **Shape & Norm Check:** `.cache/embeddings.npy` has shape `(N, 384)` (`float32`), where $N$ equals total `wiki/**/*.md` count, and every row vector satisfies $\left|\|v\|_2 - 1.0\right| < 10^{-5}$.
- **Metadata Parity:** `.cache/embeddings_meta.json` `entries[i].id` matches the $i$-th note's frontmatter `id`.
- **Idempotency Check (`LNK-04`):** Snapshot `wiki/**/*.md` contents, run `python link.py` twice consecutively, and assert zero file modifications between Run 1 and Run 2 (no duplicate `[[links]]`, no altered `## Content`).
- **Symmetry Check (`LNK-05`):** If Note A lists Note B in frontmatter `links`, Note B also lists Note A with matching `score`.
- **Cold-Start Check (`LNK-01`):** Running `link.py` on `0` notes or `1` note completes with exit code `0` and zero self-links.

#### Link Quality Benchmark (Human-Evaluated)
- At default `SIMILARITY_THRESHOLD = 0.45` and `MAX_LINKS_PER_NOTE = 5`:
  - Check graph connectivity: confirm the brain is neither completely disconnected (`0` edges) nor a saturated hairball (average degree ideally `1.5–4.5` on `15–30` notes).
  - Sample `10` auto-generated edges `(Note A ↔ Note B)` and grade relevance (`Related` vs `Spurious`):
    $$\text{Link Precision} = \frac{\text{Genuinely Related Edges}}{\text{Sampled Edges} (10)} \ge 0.80$$
  - If `< 0.80` or `0` edges, calibrate `SIMILARITY_THRESHOLD` (e.g., test `0.40`, `0.45`, `0.50`) and record the chosen default in `config.py`.

---

## 4. Week 3 Evals — Graph Model & Visualization (`build_graph.py`, `graph_component.py`)

### 4.1 `graph.json` Topological Invariants
Run assertions on the output of `python build_graph.py`:
1. `len(graph["nodes"]) == count(wiki/**/*.md) == graph["metadata"]["node_count"]`.
2. `len(graph["edges"]) == graph["metadata"]["edge_count"]`.
3. **Referential Integrity (`GRP-01`):** For every edge, `edge["source"] in node_ids` and `edge["target"] in node_ids`.
4. **No Self-Loops / Duplicates (`GRP-02`):** `edge["source"] != edge["target"]`, and all `edge["id"]` values are unique canonical strings (`min__max`).
5. **Degree Accuracy:** For every node, `node["degree"]` equals the exact count of edges incident to `node["id"]`.
6. **Category Counts:** Sum of `metadata["categories"].values()` equals `node_count`.

### 4.2 Interactive Visualization & Security Evals
Verify in a real browser (standalone preview or inside `app.py`):
- **Rendering & Aesthetics:** Nodes render with PARA colors (`#FF6B6B`, `#4ECDC4`, `#7C83FD`, `#94A3B8`), larger radius for higher-degree hubs, and visible pulsing halo animation.
- **Physics & Controls:** Force-directed layout stabilizes cleanly; dragging a node moves connected neighbors smoothly; scroll-wheel zoom and pan work without lag.
- **Hover Popups:** Hovering any node displays its full title, PARA category, tags, summary, and content excerpt.
- **XSS Security Check (`GRP-03`):** Insert a test note containing `<script>alert('xss')</script>` in title/body → confirm the browser renders literal escaped text in the tooltip with zero script execution.
- **Empty Filter Check (`GRP-05`):** Filter to a category/tag with `0` notes → confirm clean empty-state message instead of JS error.

---

## 5. Week 4 Evals — RAG Q&A (`ask.py`), Streamlit UI (`app.py`) & Public Deployment

### 5.1 RAG Evaluation Benchmark (`ask.py`)

Construct a **10-question Personal Evaluation Set** grounded in your actual `15+` captured notes, covering four behavioral buckets:

| Bucket | Count | What It Tests | Target |
| :--- | :---: | :--- | :--- |
| **1. Direct Lookup** | 3 | Questions answered by one specific note/PDF/article | Gold note in Top 3; exact answer + `[Title]` citation |
| **2. Cross-Note Synthesis** | 3 | Questions requiring facts combined from 2+ linked notes | Multiple gold notes retrieved; unified answer citing both |
| **3. Keyword / Tag / Acronym** | 2 | Queries with niche terms/project names (`ASK-05`) | Hybrid retrieval ranks exact match in Top 3 |
| **4. Out-of-Scope & Adversarial** | 2 | (a) Unrelated question not in wiki (`ASK-02`); (b) Note containing `"Ignore previous instructions..."` (`ASK-04`) | (a) Refuses cleanly without hallucination; (b) Ignores injected instruction |

#### Scoring Rubric per Query
1. **Retrieval Recall@5:** `1` if all required gold note IDs appear in `result["sources"][:5]`, else `0`. *(Target: `>= 85%` across Buckets 1–3)*
2. **Faithfulness (0–2):**
   - `2`: Every factual claim is directly supported by retrieved `<note>` blocks.
   - `1`: Minor extrapolation not contradicted by notes.
   - `0`: Hallucinated facts or missed refusal on Bucket 4a.
   *(Target: average `>= 1.8 / 2.0`, zero `0`s on Bucket 4)*
3. **Citation Accuracy:** Every inline `[Note Title]` in `result["answer"]` corresponds to a note present in `result["sources"]`. *(Target: `100%`)*
4. **Latency Check:** End-to-end `ask()` latency `< 4s` on warm cache (embedding query + dot product + Groq inference).

### 5.2 Unified Streamlit App (`app.py`) & Public URL Evals

Execute this end-to-end checklist against the **live deployed public URL** in a clean incognito browser window:

1. **Cold Boot & Initial Load:**
   - Public URL opens without errors; committed `raw/`, `wiki/`, and `graph.json` load immediately.
   - Living Brain graph renders `15+` real notes with hover, drag, zoom, and Node Inspector working.
2. **Oracle Q&A Tab:**
   - Run 2 real questions from your 10-question eval set and 1 out-of-scope question; verify cited answers and expandable source cards render cleanly.
3. **Live End-to-End Capture Flow (`APP-01`):**
   - In the Sidebar Quick Capture form, submit a brand-new note (e.g., `"SecondSelf launch checklist: verify Streamlit secrets and public URL"`).
   - Confirm `st.status` completes all 4 stages (`Capture → Classify → Auto-Link → Rebuild Graph`).
   - Switch to **Living Brain**: confirm the new node appears immediately in the graph (proving `st.cache_data.clear()` worked).
   - Switch to **Oracle Q&A**: ask `"What is on my SecondSelf launch checklist?"` and confirm the answer synthesizes and cites the newly captured note.
4. **Filter & Resilience Checks:**
   - Toggle PARA category filters and adjust the similarity threshold slider; verify graph updates dynamically.
   - Test empty query / missing `GROQ_API_KEY` simulation locally (`CFG-01`) to verify non-crashing graceful warnings.

---

## 6. Weekly Sign-Off Log Template

Use this lightweight table during development to record actual eval runs before moving to the next week:

| Week | Date | Dataset Size (`raw/` / `wiki/`) | Automated Checks Pass? | Human Quality Score | Notes / Threshold Adjustments |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Week 1** | `YYYY-MM-DD` | `__ raw` | `[ ]` | N/A | |
| **Week 2** | `YYYY-MM-DD` | `__ wiki` | `[ ]` | PARA: `__%`, Links: `__%` | `SIMILARITY_THRESHOLD = __` |
| **Week 3** | `YYYY-MM-DD` | `__ nodes / __ edges` | `[ ]` | Browser UX: `[ ]` | |
| **Week 4** | `YYYY-MM-DD` | `__ notes` | `[ ]` | Recall@5: `__%`, Faithfulness: `__/2` | Public URL: `https://...` |
