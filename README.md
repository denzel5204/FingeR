# FingeR

FingeR is an AI Analytical Workspace for working with organizational knowledge bases.

The Bank of Russia knowledge base is provided as a demonstration domain. The platform is designed to support arbitrary organizational knowledge bases, configurable retrieval pipelines, evaluation workflows, and future analysis profiles.

## Target audience

- Risk analysts
- Compliance analysts
- Data analysts in financial organizations

## Quick start

### Local setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd finreg-copilot

# 2. Create a virtual environment (Python 3.12+)
python -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
.venv\Scripts\Activate.ps1
```

```bash
# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your LLM_API_KEY

# 5. Run the app
streamlit run app/streamlit_app.py
```

### Docker setup

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env with your LLM_API_KEY

# 2. Build and start
docker compose up --build -d

# 3. Open the UIs:
#    Admin UI (4 tabs): http://localhost:8501
#    User  UI (1 tab):  http://localhost:8502

# Rebuild after code changes
docker compose build

# Reset all persisted data (history, feedback, vectorstore)
docker compose down -v
```

The Docker setup runs two Streamlit instances sharing the same data:

| Service | Role | Port | Tabs |
|---------|------|------|------|
| `rag-admin` | admin | 8501 | All 4 tabs (Analytics, Query, KBs, Eval) |
| `rag-user`  | user  | 8502 | Query only |

**Shared volumes** ensure data persists across restarts:

- `./data:/app/data` — KB documents, chunks, history, feedback, eval reports
- `./config:/app/config` — knowledge base configuration files
- `./vectorstore:/app/vectorstore` — ChromaDB vector index

**Local LLM from Docker:** If using Ollama or another local LLM provider on the host,
set `LOCAL_LLM_CHAT_COMPLETIONS_URL` to `http://host.docker.internal:11434/v1/chat/completions`
instead of `localhost`, because `localhost` inside a container refers to the container itself.

## Why FingeR?

Organizations accumulate large collections of regulations, internal policies,
reports, manuals, and analytical documents. Finding reliable information
inside these collections is often slow and depends on employee experience.

FingeR helps analysts retrieve grounded answers from curated knowledge bases
instead of relying on general-purpose web search.

The current demo uses public Bank of Russia documents as a demonstration
knowledge base, while the architecture is designed to support multiple
knowledge bases, workspace isolation, and policy-aware model routing.

## Features

| Feature | Tab | Description |
|---------|-----|-------------|
| Corpus analytics | **Analytics** | Analytics for the current knowledge base (demo: Bank of Russia corpus) |
| Analytical queries | **Analytical Query** | Ask questions with configurable analysis modes: general, risk, statistical, summary, compliance, trend, contradiction, executive |
| Knowledge bases | **Knowledge Bases** | Create, inspect, manage knowledge bases; upload raw documents, check indexing status |
| Evaluation | **Eval** | Compare retrieval methods and answer quality for the current demonstration knowledge base |

## Architecture

```
Raw files (data/knowledge_bases/<kb_id>/raw/)
  ↓
Document Processing (src/document_processing.py)
  ├── TXT / MD parser
  ├── PDF parser (PyMuPDF)
  ├── DOCX parser (python-docx)
  ├── CSV parser (stdlib)
  └── XLSX parser (openpyxl)
  ↓
Normalization (src/document_processing.py)
  ↓
Ingest orchestrator (src/ingest.py)
  ├── URL download (legacy demo KB)
  └── Process raw files → chunk → save
  ↓
Chunking (src/chunk.py)
  ↓
chunks.jsonl
  ↓
Embed (src/embed.py) → ChromaDB vectorstore
  ├── Dense retrieval
  └── BM25 retrieval
        ↓
RRF fusion (hybrid merge)
  ↓
Cross-encoder reranker
  ↓
LLM generation
  ↓
Application output
└── Answer (mode-dependent structure)
```

The pipeline ingests and parses source documents from the configured knowledge
base (currently public Bank of Russia documents), generates embeddings, builds
retrieval indexes, reranks results, and produces grounded answers with source
citations.

`src/document_processing.py` is the single source of truth for file-to-text
conversion. Adding a new document type requires implementing one parser and
registering it in `DOCUMENT_PARSERS` — no other code changes. `src/parse.py`
is a deprecated legacy CLI and must not be used by new code.

## Project structure

```
finreg-copilot/
├── app/                              # Streamlit UI (single entry point)
├── src/                              # All Python modules — ingest, retrieval, RAG, eval
├── data/
│   ├── knowledge_bases/<kb_id>/      #   KB-scoped data (active)
│   ├── raw/ (deprecated)             #   legacy — see note below
│   └── processed/ (deprecated)       #   legacy — see note below
├── vectorstore/
│   ├── knowledge_bases/<kb_id>/      #   KB-scoped ChromaDB (active)
│   ├── chroma.sqlite3 (deprecated)   #   legacy — see note below
│   └── <uuid>/ (deprecated)          #   legacy — see note below
├── evals/                            # Evaluation queries and results (JSON)
├── reports/                          # Reserved for generated reports
├── .streamlit/                       # Streamlit server configuration
├── notebooks/                        # Exploration notebooks
├── tests/                            # Tests
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

The `src/` directory contains all application logic:
pipelines (ingest, parse, chunk, embed), retrieval (dense, BM25, hybrid,
reranker), RAG generation (context assembly, LLM calls, analysis mode instructions),
and evaluation (retrieval metrics, answer dataset generation).

## Configuration (.env)

Copy `.env.example` to `.env` and set the required values.

> **Security:** `.env` contains real API keys — it must **never** be committed.
> `.env.example` is a safe template with placeholder values.

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `LLM_API_KEY` | Yes | — | API key for the LLM provider |
| `LLM_MODEL` | No | `openrouter/owl-alpha` | Model name (e.g. `<provider/model>`) |
| `LLM_CHAT_COMPLETIONS_URL` | Yes | — | OpenAI-compatible endpoint URL |
| `EMBEDDING_MODEL` | No | `deepvk/USER-bge-m3` | Sentence-transformer embedding model |
| `RERANKER_MODEL` | No | `BAAI/bge-reranker-v2-m3` | Cross-encoder reranker model |
| `APP_ROLE` | No | `admin` | UI access level: `admin` (4 tabs) or `user` (1 tab — Analytical Query only) |

**Provider examples for `LLM_CHAT_COMPLETIONS_URL`:**

- OpenRouter (free model example: `openrouter/owl-alpha`): `https://openrouter.ai/api/v1/chat/completions`
- DeepSeek: `https://api.deepseek.com/v1/chat/completions`
- Google Gemini: `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`

## Streamlit tabs

### Analytics
Corpus overview: total chunks, unique sources, average text length,
distribution bar chart by source, and a filterable source table.

### Analytical Query
Russian-language RAG question answering with configurable analysis modes. Available modes: General Analysis, Risk Analysis, Statistical Analysis, Summary, Compliance Analysis, Trend Analysis, Contradiction Detection, and Executive Summary. New modes can be added by editing `src/analysis_profiles.py` — no other code changes required. Analysis depth presets (Quick / Balanced / Deep analysis) control retrieval depth, with optional advanced retrieval settings for manual tuning. An optional checkbox reveals the raw context passed to the LLM. Sources are displayed grouped by URL with compact fragment IDs.

### Knowledge Bases
Create and manage multiple knowledge bases from the UI. Each KB has:
- Visible metadata (id, name, visibility, LLM policy)
- Raw document upload (.txt, .md, .pdf, .docx, .csv, .xlsx)
- Status indicators: document count, chunks, vector index, reports

New KBs are created with an `id`, display name, description, visibility
(Public / Internal / Restricted), and configurable LLM policy. Configs
are saved as JSON in `config/knowledge_bases/` and are immediately
available across all tabs.

After uploading documents, click **"Обработать и обновить индекс"** to
run the full pipeline: ingestion (parse → normalize → chunk) followed
by embedding into the vectorstore. CLI commands are also available as
an alternative.

The ingestion pipeline processes all supported file types (txt, md, pdf,
docx, csv, xlsx) through the modular document processing pipeline in
`src/document_processing.py`. Unsupported files are recorded and
skipped without stopping the pipeline.

**Current limitations:** No OCR for scanned PDFs, no image support,
no PowerPoint processing, no incremental indexing (full re-ingest
required).

### Eval
A **leaderboard expander** at the top compares all knowledge bases by
composite quality score, expert score, LLM eval, user feedback, and
data volume (history, feedback, LLM eval counts). Below it, three
blocks for the selected KB:

1. **Оценка поиска и ответов** — retrieval metrics comparison table
   (Hit@1/3/5, MRR, mean rank) across Dense, BM25, Hybrid, and Reranked
   methods, plus per-query expanders showing top-5 results. Answer quality
   evaluation summary (completed, errors, annotated, grounded %,
   avg completeness, avg usefulness) and per-query expanders showing
   answer text, sources table, and annotation fields.
2. **Пользовательская оценка** — aggregate feedback counts
   (positive/negative) and recent comments collected from the query tab.
   See "Query History and User Feedback" below.
3. **Сводный балл качества** — composite quality score
   (0.5 × expert + 0.3 × auto + 0.2 × user) with dynamic weight
   normalization. Shows component breakdown with per-source scores
   or "—" for unavailable components, coverage caption, and
   methodology expander. Uses read-only data from `answer_eval_results.json`,
   feedback, and LLM evaluations.
4. **Экспорт данных** — collapsed expander at the bottom with CSV/JSON/XLSX
   download buttons for leaderboard, history, feedback, and LLM evaluations.

### Query History and User Feedback

Every question asked in the "Analytical Query" tab is saved to a
per-knowledge-base history file (`data/history/<kb_id>.jsonl`). Sources are
stored in compact form (rank, title, URL, chunk ID only — no source text).

After an answer is displayed, the user can rate it as useful or not useful
with an optional comment. Feedback is stored in
`data/feedback/<kb_id>.jsonl`.

The Evaluation tab shows aggregate feedback metrics (total, positive/negative
count, positive ratio, recent comments). This data can complement LLM-based
or expert answer evaluation in future releases.

### Automatic LLM Evaluation

Generated answers can be scored by a judge LLM on groundedness, completeness,
usefulness, citation quality, and hallucination risk. Click **"Оценить ответ
автоматически"** after any answer in the Analytical Query tab.

Results are stored append-only in `data/llm_eval/<kb_id>.jsonl` and feed into
the Quality Dashboard's composite score via the "Автоматическая оценка"
component.

Evaluation is optional and button-triggered. It does not block answer generation,
does not run automatically, and does not affect retrieval or the RAG prompt.

## Data pipeline

These steps populate the demonstration knowledge base by downloading and
processing public Bank of Russia documents. They are one-time setup; the app
works with pre-existing data.

Knowledge base configurations live in
[config/knowledge_bases/](config/knowledge_bases/).

The default configuration is [config/knowledge_bases/demo.json](config/knowledge_bases/demo.json).

Additional knowledge bases can be added by creating another JSON file
in this directory. No ingestion code changes are required.

Generated data is stored per knowledge base:

- `data/knowledge_bases/<kb_id>/raw/` — raw downloads
- `data/knowledge_bases/<kb_id>/processed/` — parsed documents and chunks
- `data/knowledge_bases/<kb_id>/reports/` — pipeline run reports
- `vectorstore/knowledge_bases/<kb_id>/` — ChromaDB vector index

> **Deprecated paths**
> The root-level directories `data/raw/`, `data/processed/`, and the
> root-level `vectorstore/` ChromaDB files are legacy artifacts from an
> earlier single-KB layout.  They are no longer written or read by the
> current pipeline — only KB-scoped paths under `data/knowledge_bases/`
> and `vectorstore/knowledge_bases/` are active.
>
> These legacy files are retained only as a fallback when `--kb` is
> omitted — all CLI tools now support KB-scoped routing via `--kb`.

All offline pipeline commands support the same KB selection flags:

```bash
python -m src.ingest --kb demo
python -m src.parse --kb demo
python -m src.chunk --kb demo
python -m src.embed --kb demo
python -m src.retrieve "запрос" --kb demo
python -m src.eval_retrieval --kb demo
python -m src.eval_bm25 --kb demo
python -m src.eval_hybrid --kb demo
python -m src.eval_rerank --kb demo
python -m src.eval_answers --kb demo
python -m src.eval_history --kb demo    # batch LLM evaluation of saved history
python -m src.rag_answer "запрос" --kb demo
```

The Streamlit app includes a Knowledge Base sidebar selector.
The selected KB determines which processed chunks and vectorstore are loaded.
The default demo KB is **Bank of Russia Demo**.

## Knowledge base configuration schema

Each JSON file in `config/knowledge_bases/` describes one knowledge base.

| Field | Type | Description |
|-------|------|-------------|
| `schema_version` | int | Config schema version (currently 1) |
| `id` | string | Unique knowledge base identifier |
| `name` | string | Display name shown in the UI |
| `description` | string | Human-readable description |
| `visibility` | string | `public`, `private`, or `unknown` after normalization |
| `llm_policy.allow_cloud` | bool | Whether cloud LLM calls are permitted for this KB |
| `llm_policy.allow_local` | bool | Whether local/corporate LLM calls are permitted for this KB |
| `sources` | array | List of source document definitions |

Missing or malformed policy fields default to a safe local-only configuration:
`visibility="unknown"`, `allow_cloud=false`, `allow_local=true`.

When `llm_policy.allow_cloud` is `true` (or policy is not passed), the
existing cloud provider is used (`LLM_*` settings).

When `llm_policy.allow_cloud` is `false` and `allow_local` is `true`,
the local/corporate provider is used (`LOCAL_LLM_*` settings).
`LOCAL_LLM_CHAT_COMPLETIONS_URL` and `LOCAL_LLM_MODEL` are required for
local routing; `LOCAL_LLM_API_KEY` is optional.

When both `allow_cloud` and `allow_local` are `false`, generation is
blocked with a policy error.

The Streamlit sidebar shows provider configuration readiness (configured
or missing fields) inline. Connectivity checks are not automated; they
require manual testing.

No automatic fallback, health checks, or provider priority is implemented yet.

Existing CLI/internal callers that do not pass an `llm_policy` dict remain
unaffected (backward compatible, no enforcement).

See [config/knowledge_bases/demo.json](config/knowledge_bases/demo.json)
for a complete example.

## Evaluation workflow

```bash
# Retrieval evaluation (omit --kb for legacy evals/ output)
python -m src.eval_retrieval
python -m src.eval_bm25
python -m src.eval_hybrid
python -m src.eval_rerank

# With --kb, results are written to <kb>/reports/ instead
python -m src.eval_retrieval --kb demo
python -m src.eval_bm25 --kb demo
python -m src.eval_hybrid --kb demo
python -m src.eval_rerank --kb demo

# Answer evaluation — generates dataset for manual annotation
python -m src.eval_answers
python -m src.eval_answers --force
python -m src.eval_answers --kb demo

# Edit the output JSON file to annotate, then refresh the Eval tab
# (legacy: evals/answer_eval_results.json, KB-scoped: <kb>/reports/answer_eval_results.json)
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root directory, or set `PYTHONPATH=.` |
| `LLM_API_KEY is not set` | Create `.env` from `.env.example` and set `LLM_API_KEY` |
| `429 Too Many Requests` (Gemini) | Free-tier rate limits are low. Wait a few minutes between runs, or switch to a different provider |
| Docker build is slow | The first build downloads embedding and reranker models (~2–3 GB). Use `docker compose build` for normal rebuilds. Use `docker compose build --no-cache` only when cache causes problems or you need a completely clean rebuild |
| `docker: command not found` | Install Docker Desktop and ensure it is running |
| `docker compose config` → no configuration file provided | Run the command from the project root directory (the directory containing `docker-compose.yml`) |
| Docker on WSL | Enable WSL 2 backend in Docker Desktop settings |

## Product Roadmap

Planned platform capabilities:

- Analysis Profiles: configurable answer modes for different analytical roles such as general analysis, risk analysis, statistical analysis, and executive summary.
- User-managed knowledge bases
- Public and private document collections
- Workspace isolation
- Policy-aware LLM routing
- Configurable retrieval pipelines |
