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

Current phase: Day 2 — source ingestion.

Day 2 goal:

* implement data ingestion only;
* download official Bank of Russia sources into `data/raw`;
* save each downloaded file together with metadata;
* keep the script simple and runnable with `python -m src.ingest`.

Allowed on Day 2:

* create `src/ingest.py`;
* define a small curated `SOURCES` list;
* download official HTML/PDF sources;
* save raw files under `data/raw/<category>/`;
* save metadata as `<source_id>.metadata.json`;
* log download progress and errors.

Not allowed on Day 2:

* do not parse PDF/HTML contents yet;
* do not implement chunking;
* do not implement embeddings;
* do not implement Chroma indexing;
* do not implement BM25;
* do not implement reranking;
* do not implement RAG answer generation;
* do not modify Streamlit UI unless explicitly asked;
* do not implement Docker yet.

## Data source rules

Use only official Bank of Russia sources for the MVP corpus.

Preferred source categories:

* complaint statistics and reports;
* behavioral surveillance pages;
* artificial intelligence on the financial market page;
* selected official letters or recommendations if explicitly requested.

Do not use forums, review websites, social media, or unofficial noisy sources unless explicitly requested.

For Day 2, source URLs should be from official Bank of Russia domains only:
- `https://www.cbr.ru/`
- `https://cbr.ru/`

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
