# FinReg Copilot

A Python/Streamlit/RAG MVP for analyzing public Bank of Russia complaint reports and regulatory materials.

## Target audience

- Risk analysts
- Compliance analysts
- Data analysts in financial organizations

## MVP scope

1. **Complaint analytics** — visualise and explore Bank of Russia complaint reports
2. **RAG search** — retrieve relevant passages from official regulatory materials
3. **Risk memo** — generate risk memos with cited sources
4. **Evaluation** — minimal page to assess output quality

## Project structure

```
finreg-copilot/
├── app/
│   └── streamlit_app.py          # Streamlit entry point
├── src/
│   ├── __init__.py
│   ├── config.py                 # Paths and environment config
│   ├── ingest.py                 # Source download script
│   ├── parse.py                  # Text extraction script
│   └── chunk.py                  # Document chunking script
├── data/
│   ├── raw/                      # Source PDFs / downloads
│   └── processed/                # Cleaned / chunked data
├── vectorstore/                  # ChromaDB persistent storage
├── evals/                        # Evaluation results
├── notebooks/                    # Exploration notebooks
├── reports/                      # Generated memos
├── tests/                        # Tests
├── .env.example                  # Public configuration template
├── requirements.txt
└── README.md
```

## Local setup

1. **Clone the repository**

   ```bash
   git clone <repo-url>
   cd finreg-copilot
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   source .venv/bin/activate # macOS/Linux
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**

   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

5. **Ingest source data** (Day 2+)

   ```bash
   python -m src.ingest
   ```

6. **Parse raw documents** (Day 3+)

   ```bash
   python -m src.parse
   ```

7. **Chunk parsed documents** (Day 4+)

   ```bash
   python -m src.chunk
   ```

8. **Run the app**

   ```bash
   streamlit run app/streamlit_app.py
   ```

## Planned roadmap

| Day | Scope |
|-----|-------|
| 1   | Project skeleton — structure, config, Streamlit shell |
| 2   | Data ingestion — download / parse Bank of Russia complaints |
| 3   | Embedding pipeline — chunk, embed, store in ChromaDB |
| 4   | Retrieval — semantic search + BM25 hybrid |
| 5   | RAG pipeline — LLM generation with cited sources |
| 6   | Risk memo generation |
| 7   | Evaluation page and final polish |

## Day 1 notes

The following are intentionally **not implemented** on Day 1:

- RAG retrieval
- PDF parsing
- Embedding generation
- Vector store population
- Docker setup
- LLM generation
- Real data loading
