# FingeR

FingeR is an AI Analytical Workspace for working with organizational knowledge bases. It enables risk analysts, compliance analysts, and data analysts to retrieve grounded, citation-backed answers from curated document collections.

The Bank of Russia knowledge base is provided as a demonstration domain. The platform is designed to support arbitrary organizational knowledge bases, configurable retrieval pipelines, evaluation workflows, and analysis profiles.

## Target Audience

- Risk analysts
- Compliance analysts
- Data analysts in financial organizations

## Features

| Feature | Tab | Description |
|---|---|---|
| Corpus analytics | Analytics | KB overview: chunks, sources, storage volume, token statistics, query performance |
| Analytical queries | Analytical Query | Russian-language RAG with 8 analysis modes |
| Knowledge base management | Knowledge Bases | Create, upload, download, index, and delete KBs from the UI |
| Retrieval evaluation | Evaluation | Dense, BM25, Hybrid, and Reranker metrics (Hit@k, MRR) |
| Answer quality | Evaluation | Composite score (expert + auto + user), cross-KB leaderboard |
| User feedback | Analytical Query | Thumbs up/down with optional comment per answer |
| LLM auto-evaluation | Analytical Query | Judge LLM scores on groundedness, completeness, usefulness, citation quality, hallucination risk |
| Data export | Evaluation | CSV / JSON / XLSX for leaderboard, history, feedback, LLM evaluations |

### Implemented Capabilities

- Multiple knowledge bases with workspace isolation
- File upload (drag-drop) — 8 supported formats
- URL ingestion — download documents from web URLs
- Source deletion and knowledge base deletion
- OCR support for scanned PDFs and images (Tesseract)
- Hybrid retrieval: dense (ChromaDB) + BM25 + RRF fusion + cross-encoder reranking
- 8 structured analysis profiles with dedicated prompt templates
- Cloud / local LLM routing per knowledge base policy
- Automatic provider fallback with retry
- Analytics dashboard with storage, token, and performance metrics
- Query history with rich metadata (per-KB append-only JSONL)
- Concurrent index lock with stale timeout (1800 s)
- Admin / user role separation (env var driven)
- Docker deployment (dual services, shared volumes)

## Architecture

```
Raw files (data/knowledge_bases/<kb_id>/raw/)
  ↓
Document Processing (src/document_processing.py)
  ├── TXT / MD parser
  ├── PDF parser (PyMuPDF + OCR fallback)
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
Chunking (src/chunk.py) — 2000 char / 250 overlap / SHA256 IDs
  ↓
chunks.jsonl
  ↓
Embed (src/embed.py) → ChromaDB vectorstore
  ├── Dense retrieval (ChromaDB + SentenceTransformer)
  └── BM25 retrieval (rank_bm25)
        ↓
RRF fusion (hybrid merge)
  ↓
Cross-encoder reranker (BAAI/bge-reranker-v2-m3)
  ↓
LLM generation (provider-agnostic, policy-routed)
  ↓
Application output
  └── Answer (mode-dependent structure)
```

The pipeline ingests and parses source documents from the configured knowledge base, generates embeddings, builds retrieval indexes, reranks results, and produces grounded answers with source citations.

`src/document_processing.py` is the single source of truth for file-to-text conversion. Adding a new document type requires implementing one parser and registering it in `DOCUMENT_PARSERS` — no other code changes.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12+ |
| UI Framework | Streamlit |
| Vector Database | ChromaDB (persistent) |
| Embedding Model | `deepvk/USER-bge-m3` (SentenceTransformer) |
| Reranker Model | `BAAI/bge-reranker-v2-m3` (CrossEncoder) |
| Lexical Search | `rank-bm25` |
| LLM Interface | OpenAI-compatible HTTP API |
| Containerization | Docker + docker-compose |
| OCR | Tesseract (rus+eng) |

## Supported File Formats

| Format | Extension | Parser | OCR Support |
|---|---|---|---|
| PDF | `.pdf` | PyMuPDF | Tesseract fallback for scanned pages |
| Word | `.docx` | python-docx | — |
| Excel | `.xlsx` | openpyxl | — |
| CSV | `.csv` | stdlib csv | — |
| Plain Text | `.txt` | stdlib | — |
| Markdown | `.md` | stdlib | — |
| HTML | `.html`, `.htm` | BeautifulSoup | — |
| Images | `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp` | pytesseract | Primary method |

### OCR Support

Scanned PDFs and images are processed through Tesseract OCR with Russian and English language support. The PDF parser uses PyMuPDF for digital text and falls back to Tesseract when a page contains fewer than 300 characters. Image files use Tesseract as the primary extraction method.

Requires `tesseract-ocr` with `tesseract-ocr-rus` and `tesseract-ocr-eng` packages (included in the Docker image).

## Knowledge Base Management

Knowledge bases are configured via JSON files in `config/knowledge_bases/`. Each KB has:

- ID, display name, description
- Visibility (public / internal / restricted)
- LLM policy (cloud allowed, local allowed)
- List of source document definitions

New KBs can be created from the Streamlit UI or by adding a JSON file to the config directory. All KB operations are available through the "Knowledge Bases" tab (admin role).

### KB Configuration Schema

| Field | Type | Description |
|---|---|---|
| `schema_version` | int | Config schema version (1) |
| `id` | string | Unique knowledge base identifier |
| `name` | string | Display name shown in the UI |
| `description` | string | Human-readable description |
| `visibility` | string | `public`, `private`, or `unknown` |
| `llm_policy.allow_cloud` | bool | Whether cloud LLM calls are permitted |
| `llm_policy.allow_local` | bool | Whether local LLM calls are permitted |
| `sources` | array | Source document definitions (URL, title, category) |

The default configuration is `config/knowledge_bases/demo.json`.

## Retrieval Pipeline

The production retrieval pipeline (`retrieve_context()` in `src/rag_answer.py`) executes four stages:

1. **Dense retrieval** — query ChromaDB with SentenceTransformer embeddings (cosine similarity)
2. **BM25 lexical retrieval** — bag-of-words search via `rank_bm25`
3. **Hybrid fusion** — Reciprocal Rank Fusion (RRF) merging dense + BM25 candidates
4. **Cross-encoder reranking** — score top candidates with `BAAI/bge-reranker-v2-m3`

Parameters:

| Preset | top_k | candidate_k |
|---|---|---|
| Быстрый (Fast) | 3 | 10 |
| Сбалансированный (Balanced) | 5 | 20 |
| Глубокий анализ (Deep) | 8 | 40 |

Admin users can override these with manual sliders.

Each knowledge base maintains its own ChromaDB collection at `vectorstore/knowledge_bases/<kb_id>/`.

## Analysis Profiles

Eight analysis profiles determine the structure and focus of generated answers:

| Profile ID | Label | Focus |
|---|---|---|
| `general` | Общий анализ | Flexible, no strict structure |
| `risk` | Оценка рисков | Risk assessment with recommendations |
| `calculations` | Расчёты и статистика | Numerical data, tables, trends |
| `executive_summary` | Краткая сводка | 2–3 paragraph summary |
| `compliance` | Проверка соответствия | Regulatory compliance assessment |
| `version_compare` | Сравнение версий | Document version differences |
| `conflict` | Поиск противоречий | Source discrepancy detection |
| `management_brief` | Управленческое резюме | Executive decision brief |

Each profile has a dedicated prompt template (base instruction + profile-specific instruction) defined in `src/analysis_profiles.py`. Adding a new profile requires one entry in `PROFILES` — no other code changes.

## LLM Routing Policy

FingeR supports any OpenAI-compatible LLM provider — cloud (OpenRouter, DeepSeek, Gemini) or local (Ollama, LM Studio, vLLM).

Per-knowledge-base policy controls routing:

| `allow_cloud` | `allow_local` | Behaviour |
|---|---|---|
| true | true | Try cloud first; fall back to local on failure |
| true | false | Cloud only |
| false | true | Local only |
| false | false | Generation blocked with policy error |

Retry logic: 3 attempts per provider (rate limit: 5s/15s sleeps; transient: 5s/10s sleeps; other errors immediate fail). If all attempts on the primary provider fail, the fallback provider is used.

Configured via `LLM_*` environment variables for cloud and `LOCAL_LLM_*` for local.

## Docker Deployment

The Docker setup runs two Streamlit instances sharing the same data volume:

| Service | Role | Port | Tabs |
|---|---|---|---|
| `rag-admin` | admin | 8501 | All 4 tabs |
| `rag-user` | user | 8502 | Query only |

**Shared volumes:**

- `./data:/app/data` — KB documents, chunks, history, feedback, eval reports
- `./config:/app/config` — knowledge base configuration files
- `./vectorstore:/app/vectorstore` — ChromaDB vector index

**Local LLM from Docker:** Use `http://host.docker.internal:11434/v1/chat/completions` instead of `localhost` when connecting to a host-based LLM provider (Ollama, etc.).

### Quick Start

```bash
# 1. Clone the repository
git clone <repo-url>
cd finreg-copilot

# 2. Configure environment
cp .env.example .env
# Edit .env with your LLM_API_KEY

# 3. Build and start
docker compose up --build -d

# 4. Open the UIs:
#    Admin UI (4 tabs): http://localhost:8501
#    User  UI (1 tab):  http://localhost:8502

# Rebuild after code changes
docker compose build

# Reset all persisted data (history, feedback, vectorstore)
docker compose down -v
```

### Local Setup

```bash
# 1. Create a virtual environment (Python 3.12+)
python -m venv .venv

# Activate:
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env with your LLM_API_KEY

# 4. Run the app
streamlit run app/streamlit_app.py
```

## Environment Variables

Copy `.env.example` to `.env` and set the required values.

> **Security:** `.env` contains real API keys — it must **never** be committed. `.env.example` is a safe template with placeholder values.

### Required

| Variable | Description |
|---|---|
| `LLM_API_KEY` | API key for the LLM provider (OpenRouter, DeepSeek, etc.) |

### Optional

| Variable | Default | Description |
|---|---|---|
| `LLM_MODEL` | `openrouter/owl-alpha` | Model name (e.g. `<provider/model>`) |
| `LLM_CHAT_COMPLETIONS_URL` | — | OpenAI-compatible endpoint URL |
| `LOCAL_LLM_CHAT_COMPLETIONS_URL` | — | Local LLM endpoint (Ollama, LM Studio) |
| `LOCAL_LLM_MODEL` | — | Local LLM model name |
| `LOCAL_LLM_API_KEY` | — | Local LLM API key (optional for Ollama) |
| `LOCAL_LLM_PROVIDER` | `openai-compatible` | Local LLM provider type |
| `EMBEDDING_MODEL` | `deepvk/USER-bge-m3` | Sentence-Transformer embedding model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder reranker model |
| `MAX_CONTEXT_CHARS` | `5000` | Max characters for RAG context |
| `APP_ROLE` | `admin` | UI access level: `admin` (4 tabs) or `user` (query only) |
| `TESSERACT_CMD` | — | Tesseract executable path (auto-detected if unset) |

### Provider URL Examples

- **OpenRouter:** `https://openrouter.ai/api/v1/chat/completions`
- **DeepSeek:** `https://api.deepseek.com/v1/chat/completions`
- **Google Gemini:** `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`
- **Ollama (local):** `http://localhost:11434/v1/chat/completions`
- **LM Studio (local):** `http://localhost:1234/v1/chat/completions`

## Cloudflare Tunnel

To publish the admin UI securely without opening firewall ports:

```bash
cloudflared tunnel --url http://localhost:8501 --protocol quic --edge-ip-version 4
```

This creates a public URL forwarding to the local Streamlit instance. The `--protocol quic` and `--edge-ip-version 4` flags improve reliability on IPv4-only networks.

## Project Structure

```
finreg-copilot/
├── app/
│   └── streamlit_app.py              # Streamlit UI (role-gated tabs)
├── src/                               # Python modules — ingest, retrieval, RAG, eval
│   ├── config.py                      # Environment config, path helpers
│   ├── roles.py                       # APP_ROLE → admin/user gating
│   ├── knowledge_base.py              # KB config loader
│   ├── analysis_profiles.py           # 8 analysis profiles with prompts
│   ├── document_processing.py         # Parser registry — 8 formats
│   ├── chunk.py                       # Text chunking
│   ├── ingest.py                      # URL download → parse → chunk
│   ├── embed.py                       # Embedding → ChromaDB
│   ├── indexing_workflow.py           # Ingest + embed orchestration
│   ├── retrieve.py                    # Dense retrieval (ChromaDB)
│   ├── bm25_retrieve.py               # BM25 lexical retrieval
│   ├── hybrid_retrieve.py             # RRF fusion
│   ├── rerank_retrieve.py             # Cross-encoder reranking
│   ├── rag_answer.py                  # Full RAG pipeline
│   ├── llm.py                         # Provider-agnostic LLM client
│   ├── history.py                     # Query history (JSONL)
│   ├── feedback.py                    # User feedback (JSONL)
│   ├── llm_eval.py                    # LLM judge evaluation
│   ├── eval_utils.py                  # Evaluation results loader
│   ├── eval_retrieval.py              # Dense retrieval metrics
│   ├── eval_bm25.py                   # BM25 metrics
│   ├── eval_hybrid.py                 # Hybrid metrics
│   ├── eval_rerank.py                 # Reranker metrics
│   ├── eval_answers.py                # Answer eval dataset
│   ├── eval_history.py                # Batch LLM eval
│   ├── quality_dashboard.py           # Composite quality scores
│   ├── leaderboard.py                 # Cross-KB leaderboard
│   ├── export_data.py                 # CSV/JSON/XLSX export
│   └── kb_management.py               # KB CRUD operations
├── config/knowledge_bases/            # KB config JSON files
├── data/
│   ├── history/                       # Query history (per KB)
│   ├── feedback/                      # User feedback (per KB)
│   ├── llm_eval/                      # LLM evaluations (per KB)
│   └── knowledge_bases/<kb_id>/       # Raw, processed, reports
├── vectorstore/knowledge_bases/<kb_id>/  # ChromaDB per KB
├── evals/                             # Evaluation queries and results
├── Dockerfile                         # python:3.12-slim + Tesseract
├── docker-compose.yml                 # Admin + user services
├── .env.example                       # Environment variable template
├── requirements.txt                   # Python dependencies
└── README.md
```

## Runtime Data and Git Policy

The following directories contain locally generated runtime artifacts and are **not intended to be committed**:

| Path | Content |
|---|---|
| `data/history/` | Query history JSONL files (per KB) |
| `data/feedback/` | User feedback JSONL files (per KB) |
| `data/llm_eval/` | LLM evaluation JSONL files (per KB) |
| `data/knowledge_bases/` | Raw documents, processed chunks, pipeline reports |
| `vectorstore/` | ChromaDB vector indexes (per KB) |

These are excluded via `.gitignore`. Only source code, configuration templates, and documentation should be version-controlled. The first indexing run will create the necessary directories automatically.

## CLI Commands

All pipeline stages are available as CLI modules with `--kb` support:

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
python -m src.eval_history --kb demo
python -m src.rag_answer "запрос" --kb demo
```

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from project root, or set `PYTHONPATH=.` |
| `LLM_API_KEY is not set` | Create `.env` from `.env.example` and set `LLM_API_KEY` |
| `429 Too Many Requests` | Free-tier rate limits are low. Wait or switch providers |
| Docker build is slow | First build downloads ~2–3 GB of ML models. Use `docker compose build` for normal rebuilds |
| `docker: command not found` | Install Docker Desktop and ensure it is running |
| Docker on WSL | Enable WSL 2 backend in Docker Desktop settings |

## License

This project is provided for educational and demonstration purposes.
