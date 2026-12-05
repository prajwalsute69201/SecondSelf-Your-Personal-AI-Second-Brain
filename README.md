# SecondSelf — Personal AI Second Brain

**SecondSelf** is a local-first, AI-augmented Personal Knowledge Management (PKM) pipeline and interactive web application. Capture any plain-text note, web URL, or local file (`PDF`, `MD`, `TXT`, binary attachments), automatically classify and file it into a **PARA** Markdown wiki (`Projects`, `Areas`, `Resources`, `Archives`), auto-link related notes with local embeddings, explore your knowledge as a live force-directed **Living Brain** graph, and ask plain-English questions grounded strictly in your own notes.

> **Live Demo:** *Pending deployment (add your deployed Streamlit Community Cloud or Hugging Face Spaces URL here after completing deployment).*

---

## Architecture & Data Flow

```mermaid
flowchart LR
    Inputs["Note / Web URL / Local File"] --> Capture["capture.py\n→ raw/<id>.json"]
    Capture --> Classify["classify.py (Groq Llama 3)\n→ wiki/<PARA>/<slug>-<8hex>.md"]
    Classify --> Link["link.py (all-MiniLM-L6-v2)\n→ .cache/ + [[links]]"]
    Link --> Graph["build_graph.py\n→ graph.json"]
    Graph --> Vis["graph_component.py\n(vis-network Living Brain)"]
    Link --> Ask["ask.py\n(Hybrid RAG + Groq Llama 3)"]
    Vis --> App["app.py\n(Unified Streamlit App)"]
    Ask --> App
```

### Key Components
- **`config.py`** — Centralized paths (`raw/`, `wiki/`, `.cache/`, `graph.json`) and settings resolved in order: `st.secrets` → environment / `.env` → defaults.
- **`capture.py`** — Unified CLI and Python API auto-detecting `note`, `link`, and `file` inputs, deduplicating by whitespace-normalized SHA-256 hash, copying binary assets to `raw/assets/`, and writing immutable records to `raw/<id>.json`.
- **`wiki_utils.py`** — Shared `pyyaml` frontmatter parser and atomic Markdown writer preserving `---` horizontal rules inside note bodies.
- **`classify.py`** — Head+Tail prompt truncation (`6,000` + `2,000` chars), Groq Llama 3 JSON-mode PARA classification with exponential-backoff retries and model fallback, and collision-free `<slug>-<8hex>.md` filing.
- **`link.py`** — Incremental CPU `sentence-transformers` (`all-MiniLM-L6-v2`) L2-normalized `float32` index in `.cache/embeddings.npy` + `embeddings_meta.json`, computing top-$K$ ($K=5$) cosine neighbors ($\tau \ge 0.45$), symmetrizing links ($A \leftrightarrow B$), and idempotently updating frontmatter `links` and `## Related Notes`.
- **`build_graph.py`** — Parses `wiki/**/*.md`, merges semantic frontmatter links and manual `[[Title]]` wikilinks into canonical undirected edges (`min__max`), supports live category/tag/weight filtering, and exports `graph.json` (plus optional standalone HTML previews).
- **`graph_component.py`** — Self-contained `vis-network` HTML/CSS/JS renderer with PARA color encoding, degree-scaled nodes, phase-shifted pulsing halos (`requestAnimationFrame`), floating hover tooltips, search/focus bar, and a slide-over note inspector.
- **`ask.py`** — Hybrid retrieval (`0.85 * cosine + 0.15 * keyword_overlap`), overlapping ~500-char chunk selection for long notes (`> 1,500` chars), XML `<note>` prompt-injection isolation within a `6,000`-token budget, and citation-grounded Groq Llama 3 synthesis.
- **`app.py`** — Unified Streamlit app combining sidebar live capture (`capture → classify → link → graph`), dynamic graph filters, **Ask Your Brain** (Oracle), **Living Brain** (Graph + Note Inspector), and **Knowledge Explorer**.

---

## Project Layout

```text
secondself/
├── DOCS/                       # Specifications, architecture, conventions, edge cases, evals
├── raw/                        # Raw capture JSON records + raw/assets/ binary copies
├── wiki/                       # Organized PARA Markdown notes
│   ├── Projects/
│   ├── Areas/
│   ├── Resources/
│   └── Archives/
├── .cache/                     # Local embeddings.npy + embeddings_meta.json (gitignored)
├── .streamlit/
│   ├── config.toml             # Dark/slate UI theme & upload limit (10 MB)
│   └── secrets.toml.example    # Streamlit Cloud secrets template
├── config.py
├── capture.py
├── wiki_utils.py
├── classify.py
├── link.py
├── build_graph.py
├── graph_component.py
├── ask.py
├── app.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## Local Setup

1. **Create and activate a virtual environment (Python 3.10+):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux: `source .venv/bin/activate`)*

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Groq API key (free keys available at `https://console.groq.com/keys`):
   ```dotenv
   GROQ_API_KEY=gsk_...
   GROQ_MODEL=openai/gpt-oss-120b
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   SIMILARITY_THRESHOLD=0.45
   MAX_LINKS_PER_NOTE=5
   RAG_TOP_K=5
   RAG_MIN_SCORE=0.25
   ```
   > **Running without `GROQ_API_KEY`:** `capture.py`, `link.py`, `build_graph.py`, graph browsing, and vector-only retrieval in `app.py` continue to work; only AI classification (`classify.py`) and RAG answer synthesis (`ask.py`) require a Groq key.

4. **Launch the Streamlit app:**
   ```powershell
   streamlit run app.py
   ```

---

## CLI Reference

| Stage | Command | Options |
| :--- | :--- | :--- |
| **1. Capture** | `python capture.py "<note \| url \| file_path>"` | `--type {note,link,file}`, `--title "..."`, `--force` |
| **2. Classify** | `python classify.py` | `--all` (default), `--id <capture_id>`, `--reprocess` |
| **3. Auto-Link** | `python link.py` | `--threshold 0.45`, `--max-links 5`, `--rebuild-cache` |
| **4. Build Graph** | `python build_graph.py` | `--output graph.json`, `--html preview.html`, `--preview` |
| **5. Ask (RAG)** | `python ask.py "Your question here"` | `--top-k 5`, `--min-score 0.25`, `--json` |

---

## Deployment Notes

- **Graph CDN Dependency:** The interactive graph in `graph_component.py` loads `vis-network@9.1.9` from `unpkg.com`. An inline fallback error is shown if opened completely offline without CDN access.
- **Ephemeral Cloud Storage:** Free hosting platforms (Streamlit Community Cloud / Hugging Face Spaces) use ephemeral container disks that reset on sleep or redeploy. Commit your curated `raw/`, `wiki/`, and `graph.json` to Git so the deployed URL always boots directly into a populated Living Brain; live captures created in the browser remain active for that container session.
