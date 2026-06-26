# FinReg Copilot — Agent Instructions

## Project overview

FinReg Copilot is a Python/Streamlit/RAG MVP for analyzing public Bank of Russia complaint reports and regulatory materials.

Target users:

* risk analysts;
* compliance analysts;
* data analysts in financial organizations.

MVP features:

* complaint analytics;
* RAG search over official regulatory materials;
* risk memo generation with sources;
* minimal evaluation page.

## Current sprint rules

Work day by day.

Current phase: Day 11 — RAG answer generation baseline.

Day 11 goal:

* implement basic RAG answer generation;
* use reranked retrieval results as context;
* generate a concise answer grounded only in retrieved chunks;
* include source references in the answer;
* keep generation separate from Streamlit UI.

Allowed on Day 11:

* create `src/rag_answer.py`;
* reuse `src/rerank_retrieve.py`;
* use OpenAI-compatible API only through environment variables if already configured;
* add public config examples to `.env.example` if needed;
* add generation settings to `src/config.py` if needed;
* implement CLI:
  `python -m src.rag_answer "question"`;
* print answer and sources.

Not allowed on Day 11:

* do not modify Streamlit UI yet;
* do not invent facts not present in retrieved chunks;
* do not answer without sources;
* do not touch `.env`;
* do not hardcode API keys;
* do not implement agentic workflows yet;
* do not implement memo generation yet.


## Data source rules

Use only official Bank of Russia sources for the MVP corpus.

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

* app/

  * streamlit_app.py
* src/

  * config.py
  * ingest.py
  * parse.py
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
  * rag_answer.py
* data/

  * raw/
  * processed/
* vectorstore/
* evals/
  * manual_queries.json
  * retrieval_eval_results.json
  * bm25_eval_results.json
* notebooks/
* reports/
* tests/
* .env.example
* requirements.txt
* README.md
* AGENTS.md

## Do not do unless explicitly asked

Do not create huge abstractions.

Do not add unnecessary dependencies.

Do not rewrite the whole project.

Do not touch unrelated files.

Do not use unofficial noisy data sources.

Do not invent facts about Bank of Russia documents.

If a fact is needed, mark it as a placeholder until it is loaded from source documents.
