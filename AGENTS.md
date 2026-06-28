# Knowledge Copilot Platform — Agent Instructions

## Project overview

FinReg Copilot is a Knowledge Copilot Platform — a Python/Streamlit/RAG application for building AI assistants over curated knowledge bases.

The current implementation uses public Bank of Russia documents as a demo knowledge base. Bank of Russia materials are a demonstration corpus, not the final product boundary.

The long-term direction is to support user-managed knowledge bases, configurable retrieval pipelines, and policy-aware LLM routing for public, internal, and restricted documents.

Target users:

* risk analysts;
* compliance analysts;
* data analysts in financial organizations.

Current features:

* corpus analytics for the active knowledge base;
* RAG search over curated source documents;
* risk memo generation with sources;
* retrieval and answer evaluation;
* Docker-based local deployment.

## Current sprint rules

Work day by day.


Current phase: Repositioning — Knowledge Copilot Platform.

Repositioning goal:

* reposition the project from a narrow Bank of Russia copilot to a general Knowledge Copilot Platform;
* keep Bank of Russia as the current demo public knowledge base;
* update product wording in README and Streamlit UI;
* preserve all current functionality and commands;
* avoid architectural rewrites in this phase.

Allowed during repositioning:

* update README wording;
* update AGENTS.md wording;
* update Streamlit title, headers, captions, and explanatory UI text;
* clarify that Bank of Russia is the demo knowledge base;
* add roadmap wording for user-managed knowledge bases and policy-aware LLM routing.

Not allowed during repositioning:

* do not modify retrieval/reranker algorithms;
* do not modify ingestion, parsing, chunking, or embeddings;
* do not modify LLM prompts unless explicitly requested;
* do not rename Python modules or directories yet;
* do not implement upload, multiple knowledge bases, or policy routing yet;
* do not touch .env;
* do not hardcode secrets;
* do not refactor large modules.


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
  * eval_answers.py
  * rag_answer.py
  * llm.py
  * risk_memo.py
  * eval_utils.py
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

## Architecture

Current architecture:

- src/llm.py is the only module performing HTTP requests to the LLM.
- src/rag_answer.py owns the retrieval pipeline and answer generation.
- retrieve_context() is the shared retrieval function.
- src/risk_memo.py contains only Risk Memo prompts.
- app/streamlit_app.py contains only Streamlit UI.
- Retrieval logic must not be duplicated.
- LLM calls must always go through src/llm.py.
- Current Bank of Russia corpus is treated as the default demo knowledge base.
- Future knowledge-base abstractions must be introduced incrementally and must not duplicate retrieval logic.

## Do not do unless explicitly asked

Do not create huge abstractions.

Do not add unnecessary dependencies.

Do not rewrite the whole project.

Do not touch unrelated files.

Do not use unofficial noisy data sources.

Do not invent facts about Bank of Russia documents.

If a fact is needed, mark it as a placeholder until it is loaded from source documents.
