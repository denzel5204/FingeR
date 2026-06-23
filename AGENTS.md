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

Day 1 goal:

* create only the project skeleton;
* do not implement RAG;
* do not implement PDF parsing;
* do not implement embeddings;
* do not implement Docker;
* do not implement LLM generation.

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
