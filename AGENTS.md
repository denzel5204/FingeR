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

Current phase: Day 6 — dense retrieval baseline.

Day 6 goal:

* implement dense retrieval only;
* use the existing Chroma collection `finreg_chunks`;
* use the same embedding model as indexing: `deepvk/USER-bge-m3`;
* accept a query from CLI;
* encode the query with `sentence-transformers`;
* search top-k chunks in Chroma;
* print readable ranked results with title, url, chunk_id, score/distance, and text preview;
* keep the script simple and runnable with `python -m src.retrieve "query"`.

Allowed on Day 6:

* create `src/retrieve.py`;
* read `EMBEDDING_MODEL` and `VECTORSTORE_DIR` from `src/config.py`;
* use `sentence-transformers`;
* use `chromadb`;
* query the existing Chroma collection;
* add CLI arguments such as `--top-k`;
* add logging and clear error messages.

Not allowed on Day 6:

* do not implement BM25 yet;
* do not implement hybrid retrieval yet;
* do not implement reranking yet;
* do not implement RAG answer generation yet;
* do not modify Streamlit UI unless explicitly asked;
* do not implement Docker yet;
* do not touch `.env`;
* do not rebuild embeddings unless explicitly asked.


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
* data/

  * raw/
  * processed/
* vectorstore/
* evals/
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
