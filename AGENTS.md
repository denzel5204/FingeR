# FingeR — Agent Instructions

## Project overview

FingeR is an AI Analytical Workspace — a Python/Streamlit/RAG application for building analytical assistants over curated knowledge bases.

The current implementation uses public Bank of Russia documents as a demo knowledge base. Bank of Russia materials are a demonstration corpus, not the final product boundary.

The long-term direction is to support user-managed knowledge bases, configurable retrieval pipelines, and policy-aware LLM routing for public, internal, and restricted documents.

FingeR is domain-agnostic. The Bank of Russia dataset is the demonstration domain. Future development should prioritize reusable analytical workflows, configurable analysis profiles, reusable knowledge bases, evaluation, and explainability.

Target users:

* risk analysts;
* compliance analysts;
* data analysts in financial organizations.

Current features:

* corpus analytics for the active knowledge base;
* RAG search over curated source documents;
* analysis modes: general, risk, statistical, summary, compliance, trend, contradiction, executive;
* knowledge base management UI (create KBs, upload documents, inspect status);
* document processing pipeline (parse, normalize, chunk) for txt, md, pdf, docx, csv, xlsx;
* retrieval and answer evaluation;
* Docker-based local deployment.

## Current sprint rules
Current phase:
Role-based UI gating (src/roles.py + APP_ROLE env var).

Goal:
Gate the Streamlit UI by role: admin sees 4 tabs, user sees 1 tab (Analytical
Query only). The role is driven by the APP_ROLE environment variable
(admin|user), with admin as default. No authentication, no user DB. Policy
expander and admin-only tabs are hidden for users, not just st.stop()-guarded.

Allowed:
- edit src/roles.py
- edit app/streamlit_app.py
- edit Dockerfile, docker-compose.yml, .dockerignore, .env.example
- update docs

Not allowed:
- do not change retrieval logic
- do not change eval schemas
- do not rename project paths
- do not modify generated JSON reports
- do not modify existing Bank of Russia demo data
- do not modify src/llm.py
- do not change src/config.py path helpers
- do not change src/knowledge_base.py KB config schema

## Data source rules

For the current demo knowledge base, use only official Bank of Russia sources.

Future knowledge bases may support user-managed public, internal, or restricted documents, but this phase does not implement that yet.

Preferred source categories:

* complaint statistics and reports;
* behavioral surveillance pages;
* artificial intelligence on the financial market page;
* selected official letters or recommendations if explicitly requested.

Do not use forums, review websites, social media, or unofficial noisy sources unless explicitly requested.

Every source in `src/ingest.py` must have metadata:

* `id`
* `title`
* `url`
* `doc_type`
* `category`
* `year` if applicable
* `quarter` if applicable
* `downloaded_at`
* `local_path`
* `status`
* `error` if download failed

If a source fails to download, log the error and continue with the next source.


## Development workflow

Use small steps.

Preferred workflow:

1. Plan first.
2. Wait for confirmation.
3. Edit only the requested files.
4. Show changed files.
5. Suggest exact commands for manual verification.
6. Do not claim success without test/output evidence.

## Safety rules

Never read, print, modify, or expose `.env`.

Never ask the user to paste API keys.

Never hardcode secrets.

Use `.env.example` for public configuration examples.

## Code style

Use simple readable Python.

Use `pathlib` for paths.

Use `python-dotenv` for environment variables.

Use logging for scripts.

Files inside `src/` should be runnable as modules when appropriate:
`python -m src.module_name`

## Project structure target

Expected structure:

finreg-copilot/

* config/

  * knowledge_bases/

    * demo.json
* app/

  * streamlit_app.py
* src/

  * roles.py
  * config.py
  * knowledge_base.py
  * quality_dashboard.py
  * leaderboard.py
  * document_processing.py
  * ingest.py
  * indexing_workflow.py
  * parse.py (deprecated legacy CLI — do not use in new code)
  * chunk.py
  * embed.py
  * retrieve.py
  * eval_retrieval.py
  * bm25_retrieve.py
  * eval_bm25.py
  * hybrid_retrieve.py
  * eval_hybrid.py
  * rerank_retrieve.py
  * eval_rerank.py
  * eval_answers.py
  * eval_history.py
  * export_data.py
  * rag_answer.py
  * analysis_profiles.py
  * kb_management.py
  * llm_eval.py
  * history.py
  * feedback.py
  * llm.py
  * eval_utils.py
* data/

  * history/           # <kb_id>.jsonl — per-KB query history
  * feedback/          # <kb_id>.jsonl — per-KB user feedback
  * knowledge_bases/<kb_id>/

    * raw/
    * processed/
    * reports/
  * raw/ (legacy fallback)
  * processed/ (legacy fallback)
* vectorstore/

  * knowledge_bases/<kb_id>/
* evals/

  * manual_queries.json
  * retrieval_eval_results.json
  * bm25_eval_results.json
  * ...
* .streamlit/
* notebooks/
* tests/
* Dockerfile
* docker-compose.yml
* .env.example
* requirements.txt
* README.md
* AGENTS.md

## Architecture

Current architecture:

- src/llm.py is the only module performing HTTP requests to the LLM.
- src/rag_answer.py owns the retrieval pipeline and answer generation.
- retrieve_context() is the shared retrieval function.
- src/document_processing.py owns file parsing and text normalization via a registry-based parser architecture. Adding a new document type requires implementing one parser and registering it in `DOCUMENT_PARSERS` — no other code changes.
- src/chunk.py owns the chunk schema. `chunk_parsed_document()` converts a `ParsedDocument` into chunk dicts with stable deterministic IDs. `chunk_text()` is the shared text-splitting function.
- src/ingest.py orchestrates the pipeline: downloads URL sources (backward compat), discovers raw files, calls `parse_file()` → `normalize_document()` → `chunk_parsed_document()`, writes `chunks.jsonl` and `ingest_report.json`. Exposes `ingest_kb(kb_id)` for programmatic use. No parser logic lives in ingest.py.
- src/indexing_workflow.py wires the full pipeline: calls `ingest_kb()` → `embed_kb()` with progress tracking and error handling. Used by the Streamlit UI and scriptable independently.
- src/embed.py embeds chunks into the vectorstore. Exposes `embed_kb(kb_id)` and `read_chunks(kb_id)` for programmatic use.
- src/parse.py is a deprecated legacy CLI. New code must use `document_processing.py` instead.
- src/analysis_profiles.py contains analysis mode definitions and instructions.
- src/kb_management.py handles KB creation, document upload, and status inspection.
- src/llm_eval.py is an optional judge layer: evaluates answer quality via src/llm.py, stores append-only JSONL records, and must not affect answer generation, retrieval, or history/feedback schemas.
- src/history.py owns interaction logging. `save_interaction()` writes compact source records to `data/history/<kb_id>.jsonl`. `load_history(kb_id=None)` supports per-KB and global reads.
- src/feedback.py owns user feedback storage. `save_feedback()` appends to `data/feedback/<kb_id>.jsonl` with per-interaction kb_id resolution. `summarize_feedback()` provides aggregate metrics for the Evaluation tab.
- src/quality_dashboard.py is a read-only aggregation module: loads answer_eval_results.json, computes expert score from annotations, wraps feedback for user score, and produces a weighted composite quality score with dynamic weight normalization. No writing to disk.
- src/leaderboard.py is a read-only cross-KB aggregation: computes composite quality scores, expert scores, LLM eval scores, and user scores for all knowledge bases and sorts them into a leaderboard with coverage metadata.
- src/knowledge_base.py handles KB config loading and normalization.
- src/config.py path helpers (kb_raw_dir, kb_processed_dir, etc.) must be used for KB directories.
- app/streamlit_app.py contains only Streamlit UI.
- Retrieval logic must not be duplicated.
- LLM calls must always go through src/llm.py.
- Current Bank of Russia corpus is treated as the default demo knowledge base.
- Future knowledge-base abstractions must be introduced incrementally and must not duplicate retrieval logic.
- Role-based UI gating via src/roles.py and APP_ROLE env var (admin|user).
- LLM configuration is provider-agnostic via LLM_* env vars (LLM_API_KEY, LLM_MODEL, LLM_CHAT_COMPLETIONS_URL).

## Do not do unless explicitly asked

Do not create huge abstractions.

Do not add unnecessary dependencies.

Do not rewrite the whole project.

Do not touch unrelated files.

Do not use unofficial noisy data sources.

Do not invent facts about Bank of Russia documents.

If a fact is needed, mark it as a placeholder until it is loaded from source documents.
