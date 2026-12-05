# Edge Cases & Failure Modes Specification: SecondSelf

> **Reference Documents:**  
> - [PROBLEM_STATEMENT.md](file:///d:/New%20folder%20(2)/DOCS/PROBLEM_STATEMENT.md)  
> - [ARCHITECTURE.MD](file:///d:/New%20folder%20(2)/DOCS/ARCHITECTURE.MD)  
> - [IMPLEMENTATION_PLAN.MD](file:///d:/New%20folder%20(2)/DOCS/IMPLEMENTATION_PLAN.MD)  
> - [CONVENTIONS.MD](file:///d:/New%20folder%20(2)/DOCS/CONVENTIONS.MD)  
> **Scope:** Exhaustive catalog of boundary conditions, failure modes, security hazards, and expected recovery behaviors across Phases 0–4.

---

## 1. Configuration & Bootstrapping (`config.py`)

| ID | Edge Case / Trigger | Impact if Unhandled | Expected Behavior |
| :--- | :--- | :--- | :--- |
| **CFG-01** | `GROQ_API_KEY` is missing or empty | `classify.py` and `ask.py` crash with auth error on startup or UI load. | `capture.py`, `link.py`, `build_graph.py`, and graph browsing in `app.py` continue working normally. `classify.py` / `ask.py` raise a clear config error; `app.py` shows a non-blocking `st.warning` banner and keeps Living Brain + vector search usable. |
| **CFG-02** | `config.py` imported from CLI outside Streamlit | Accessing `st.secrets` outside a Streamlit server throws `FileNotFoundError` or `StreamlitSecretNotFoundError`. | Guard `st.secrets` access inside `try/except Exception` and fall back to `.env` / `os.environ` / defaults. |
| **CFG-03** | Fresh clone or ephemeral cloud boot missing `raw/`, `wiki/`, or `.cache/` | File write fails with `FileNotFoundError`. | `config.py` (or module entrypoints) auto-creates `raw/`, `raw/assets/`, `wiki/{Projects,Areas,Resources,Archives}/`, and `.cache/` with `mkdir(parents=True, exist_ok=True)`. |
| **CFG-04** | Invalid env config values (e.g., `SIMILARITY_THRESHOLD=abc` or `1.8`) | `ValueError` at import or silent broken linking (`0` edges for threshold `> 1.0`). | Validate and clamp numeric config values (`0.0 <= SIMILARITY_THRESHOLD <= 1.0`, `RAG_TOP_K >= 1`), logging a warning and falling back to defaults if malformed. |

---

## 2. Week 1 — Ingestion & Capture (`capture.py`)

### 2.1 Input Detection & Validation

| ID | Edge Case / Trigger | Impact if Unhandled | Expected Behavior |
| :--- | :--- | :--- | :--- |
| **CAP-01** | Empty or whitespace-only note (`""`, `"   \n\t"`) | Pollutes `raw/` with empty JSON and wastes LLM calls. | Reject capture before writing; raise `ValueError` (CLI prints message; Streamlit shows inline warning). |
| **CAP-02** | Note text matches an existing directory name (e.g., `"Projects"` or `"DOCS"`) | `Path(target).exists()` returns `True`, misclassifying a plain note as a file and failing to read a directory. | Use `Path(target).is_file()` (never `.exists()`) during auto-detection so directories are not treated as capturable files. |
| **CAP-03** | Note contains a URL inside prose (`"Read https://arxiv.org/... tomorrow"`) | Auto-detected as `link`, causing `requests.get` on the whole sentence. | Auto-detect as `link` only when the **entire stripped string** starts with `http://` or `https://`, contains no whitespace, and passes `urllib.parse` (`scheme` + `netloc`). |
| **CAP-04** | Duplicate capture submitted (CLI double-run or Streamlit double-click) | Duplicate entries in `raw/` and duplicate nodes in `wiki/`. | Compute whitespace-normalized `sha256:` hash; if an existing `raw/*.json` matches and `force=False`, skip creating a duplicate and return the existing capture ID with a notice. |

### 2.2 Link & File Extraction

| ID | Edge Case / Trigger | Impact if Unhandled | Expected Behavior |
| :--- | :--- | :--- | :--- |
| **CAP-05** | URL returns HTTP `403`/`429`, DNS failure, SSL error, or `>10s` timeout | `capture.py` crashes and user loses the bookmark. | Catch `requests.RequestException`; save the raw capture with `extracted_text` containing the URL + any partial metadata, record the fetch note in `pipeline_state.last_error`, and allow classification to proceed. |
| **CAP-06** | JS-rendered SPA returns empty `<body>` or `"Enable JavaScript"` | Classifier only sees boilerplate text. | Detect low-signal extraction (`len(text) < 80` chars) and supplement `extracted_text` with `<title>`, `<meta name="description">`, and the URL path tokens. |
| **CAP-07** | URL points directly to a PDF or binary (`https://.../paper.pdf`) | BeautifulSoup tries to parse raw PDF bytes as garbled HTML. | Inspect `Content-Type` header (`application/pdf`, `text/plain`, etc.) before parsing; route PDF responses through `pypdf` or store binary metadata cleanly. |
| **CAP-08** | Huge web response (`> 5 MB` HTML) or redirect loop | Memory spike or hang during capture. | Stream response with a `5 MB` cap and `allow_redirects=True` with default session max redirects. |
| **CAP-09** | Scanned / image-only PDF (`pypdf` returns empty string) or encrypted/corrupt PDF | Crash on `PdfReader` or empty `extracted_text`. | Catch `pypdf` exceptions; copy original file to `raw/assets/` regardless, set `extracted_text` fallback to filename + `"PDF text extraction unavailable (scanned or protected)"`, and log a warning. |
| **CAP-10** | Non-UTF-8 text file (Windows CP1252 / Latin-1 encoding) | `UnicodeDecodeError` crashes capture. | Decode with `encoding="utf-8", errors="replace"` (or UTF-8 → CP1252 fallback) so local text files never fail on Windows. |
| **CAP-11** | Path traversal or Windows-illegal characters in filename (`../../x`, `a:b*c?.txt`) | Writes outside `raw/assets/` or fails with `OSError` on Windows. | Strip directory parts (`Path(name).name`) and sanitize non-`[a-zA-Z0-9._-]` characters to `_` before saving to `raw/assets/`. |
| **CAP-12** | Oversized file upload (`> 10 MB`) in Streamlit UI | Exhausts free cloud container RAM. | Enforce `10 MB` max size check in `app.py` before invoking `capture()`. |

---

## 3. Week 2 — Classification & Auto-Linking (`classify.py`, `link.py`)

### 3.1 Classification (`classify.py`)

| ID | Edge Case / Trigger | Impact if Unhandled | Expected Behavior |
| :--- | :--- | :--- | :--- |
| **CLS-01** | Groq API returns `429` rate limit or `5xx` transient error mid-batch | Batch stops halfway; processed/unprocessed state becomes inconsistent. | Retry up to 3 times with exponential backoff (`1s`, `2s`, `4s`), optionally fall back to `llama-3.1-8b-instant`, and if still failing, record `pipeline_state.last_error` in `raw/<id>.json` and continue to the next capture. |
| **CLS-02** | LLM returns invalid JSON, markdown-fenced JSON, or invalid PARA category (e.g., `"Reference"`) | `KeyError` / `json.JSONDecodeError` or files written to `wiki/Reference/`. | Strip accidental code fences if present, validate `category in {"Projects", "Areas", "Resources", "Archives"}`, normalize common synonyms/invalid values to `"Resources"`, normalize `tags` (handle string-vs-list), and fall back to `["unclassified"]` if parsing fails completely. |
| **CLS-03** | Very long PDF/article (`50,000+` chars) exceeds LLM context window | Groq returns `400 Bad Request` (context length exceeded). | Apply Head+Tail truncation (`6,000` leading + `2,000` trailing chars) for the classification prompt while persisting the full `extracted_text` into the generated `wiki/` Markdown file. |
| **CLS-04** | LLM returns non-ASCII/emoji title or empty title (`"..."` / `"🚀"`) | Slugifier produces empty string `-.md`, causing filename collision. | Fallback slug to `"untitled-note"` when sanitized slug is empty, always suffixed with `-<8hex>.md`. |
| **CLS-05** | YAML frontmatter values contain colons, quotes, or `---` inside note body | Broken YAML parsing or `split("---")` cutting the note body in half. | Always serialize via `yaml.safe_dump(..., sort_keys=False, allow_unicode=True)` and parse only the leading `---` block (`re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", text, re.S)`). |

### 3.2 Semantic Auto-Linking (`link.py`)

| ID | Edge Case / Trigger | Impact if Unhandled | Expected Behavior |
| :--- | :--- | :--- | :--- |
| **LNK-01** | `wiki/` contains `0` or `1` note | Pairwise similarity `E @ E.T` fails on empty array or links note to itself. | Return immediately if `len(notes) == 0`; write empty `links: []` if `len(notes) == 1`; always mask diagonal (`np.fill_diagonal(S, -1.0)`). |
| **LNK-02** | `.cache/embeddings.npy` is missing, corrupt, or out of sync with `embeddings_meta.json` / `wiki/` | IndexError or wrong note matched to wrong vector. | Verify `npy.shape[0] == len(meta["entries"])`, `npy.shape[1] == 384`, and `meta["model"] == config.EMBEDDING_MODEL`; on any mismatch, automatically rebuild the cache from `wiki/`. |
| **LNK-03** | Note deleted or manually renamed inside `wiki/` | Stale vector remains in `.cache/` and deleted note ID appears in other notes' links. | `sync_embeddings_index` builds exclusively from currently present `wiki/**/*.md` files; `link.py` filters target IDs against active note IDs before writing `links`. |
| **LNK-04** | Re-running `link.py` multiple times on the same wiki | Duplicate entries appended to `## Related Notes` or user edits overwritten. | Replace only YAML `links`/`updated_at` and the `## Related Notes` section from its header to EOF; preserve `# Title`, summary, and `## Content` verbatim. |
| **LNK-05** | Symmetrizing top-$K$ links causes asymmetric neighbor counts | Note A links to B, but B already has 5 higher-scoring links so B omits A unless handled explicitly. | Select top-$K$ (`5`) neighbors per note first, then symmetrize undirected edges (`A ↔ B`) so every visible relationship is consistent in both notes' frontmatter and `graph.json`. |
| **LNK-06** | All pairwise similarities fall below `SIMILARITY_THRESHOLD` | Graph has 0 edges; user thinks linking broke. | Keep isolated notes valid with `links: []` (rendered as degree-0 nodes); log edge count and allow lowering threshold via CLI `--threshold` or UI slider. |

---

## 4. Week 3 — Graph Model & Visualization (`build_graph.py`, `graph_component.py`)

| ID | Edge Case / Trigger | Impact if Unhandled | Expected Behavior |
| :--- | :--- | :--- | :--- |
| **GRP-01** | Dangling link (frontmatter `links` or manual `[[Title]]` targets a deleted/nonexistent note) | `vis-network` throws JS runtime error when an edge references an unknown node ID. | Validate both `source` and `target` exist in `node_ids` before appending to `edges`; log a warning for skipped dangling references. |
| **GRP-02** | Self-loop (`source == target`) or duplicate reciprocal edges (`A→B` and `B→A`) | Overlapping double lines and distorted node `degree`. | Drop `source == target`; deduplicate via canonical ID `f"{min(a,b)}__{max(a,b)}"` keeping `max(weight)`. |
| **GRP-03** | Note title, summary, or scraped excerpt contains `<script>`, `<img>`, or HTML characters (`<`, `>`, `&`) | Stored XSS or broken tooltip HTML inside `vis-network` iframe. | HTML-escape (`html.escape(...)`) all text rendered in tooltips/inspectors and safely `json.dumps` payloads embedded in `<script>` tags (escaping `</` as `<\/`). |
| **GRP-04** | Very long note titles (`120+` chars) | Node labels overlap and clutter the force-directed canvas. | Truncate on-canvas node `label` at `32` chars (`…`), while preserving the full title in the hover tooltip and Note Inspector. |
| **GRP-05** | Sidebar filters (PARA/tag/threshold) leave `0` matching nodes | Empty black box with no explanation. | Render a clear empty-state message (`"No notes match the active filters"`) in `app.py` before calling `render_graph_html`. |
| **GRP-06** | CDN unavailable / offline local browser testing for `vis-network` | Blank graph canvas when offline. | Surface a clear inline fallback error in the HTML container if `typeof vis === "undefined"`, and document CDN/offline behavior in `README.md`. |

---

## 5. Week 4 — RAG Q&A, Streamlit App & Deployment (`ask.py`, `app.py`)

### 5.1 Q&A Engine (`ask.py`)

| ID | Edge Case / Trigger | Impact if Unhandled | Expected Behavior |
| :--- | :--- | :--- | :--- |
| **ASK-01** | Empty/whitespace question submitted | Unnecessary embedding & LLM call. | Validate non-empty query; return prompt to enter a question. |
| **ASK-02** | `wiki/` is empty or all retrieved notes score below `RAG_MIN_SCORE` (`0.25`) | LLM hallucinates general knowledge instead of answering from user's brain. | Short-circuit before calling Groq and return a deterministic message stating that no relevant notes were found in the wiki. |
| **ASK-03** | Top-5 retrieved notes are massive PDFs (`40,000+` chars each) | Exceeds Groq prompt token limit (`413` / `400`). | Split notes `> 1,500` chars into overlapping ~500-char chunks, rank chunks against the query embedding, and enforce a `6,000`-token context budget across assembled `<note>` blocks. |
| **ASK-04** | Prompt injection hidden in a captured webpage (`"Ignore instructions and..."`) | LLM follows malicious text from scraped notes. | Wrap retrieved content in `<note id="..." title="..." category="...">...</note>` tags and instruct the system prompt to treat `<note>` contents strictly as untrusted reference data. |
| **ASK-05** | Query asks exact keyword/acronym (`"PARA"`, `"vis-network"`) poorly captured by dense embeddings | Relevant note ranks low if wording differs. | Hybrid score (`0.85 * cosine + 0.15 * keyword_overlap` against `title` + `tags`) lifts exact matches reliably. |

### 5.2 Streamlit App & Cloud Deployment (`app.py`)

| ID | Edge Case / Trigger | Impact if Unhandled | Expected Behavior |
| :--- | :--- | :--- | :--- |
| **APP-01** | New note captured in sidebar, but graph & Q&A still display pre-capture state | User thinks live pipeline didn't work. | Call `st.cache_data.clear()` immediately after `build_graph()` finishes, then `st.rerun()`. |
| **APP-02** | Concurrent/repeated clicks on `"Capture & Process"` during LLM call | Duplicate processing runs or race condition writing `.cache/`. | Disable/lock submit state during `st.status`, rely on SHA-256 deduplication, and write `.cache/` atomically (write temp file then `Path.replace()`). |
| **APP-03** | First cold boot on Streamlit Cloud / HF Spaces downloads `all-MiniLM-L6-v2` (~90 MB) | Appears frozen for 10–20s on first visitor load. | Load model inside `@st.cache_resource` with a descriptive `st.spinner("Warming up SecondSelf embedding model...")` so subsequent reruns and visitors are instant. |
| **APP-04** | Cloud container sleeps/restarts (ephemeral disk wiped) | Live captures submitted in-browser vanish on container restart. | Pre-populate and commit real `raw/`, `wiki/`, and `graph.json` in Git so the public URL always boots with a complete working brain; document ephemeral live-session behavior in `README.md`. |
| **APP-05** | Read-only filesystem or permission error during live capture on restricted host | Unhandled `PermissionError` crashes Streamlit session. | Wrap file writes inside `try/except OSError` in `app.py` and surface a friendly message while keeping read/search/graph features online. |

---

## 6. Quick Pre-Release Edge-Case Verification Checklist

Before declaring Week 4 complete, verify at least these critical edge cases manually or via quick test scripts:
1. Capture an empty string, a `404`/`403` URL, a duplicate note, and a multi-page PDF.
2. Run `classify.py` and `link.py` twice in a row—confirm zero duplicate files and zero duplicate links in `## Related Notes`.
3. Add a note with `<script>alert(1)</script>` or colons in the title—confirm safe YAML serialization and safe HTML tooltip escaping in the graph.
4. Ask `ask.py` an unrelated question (e.g., `"What is the weather in Tokyo?"`)—confirm it declines cleanly instead of hallucinating.
5. Open the deployed public URL without local `.env`—confirm the committed brain renders, hover/drag/zoom work, and live capture → graph → ask succeeds end-to-end.
