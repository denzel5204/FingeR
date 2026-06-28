"""Generate answer evaluation dataset from manual queries.

Usage:
    python -m src.eval_answers
    python -m src.eval_answers --force

Creates evals/answer_eval_results.json with null annotations for manual review.
"""
import argparse
import json
import logging
import sys
from datetime import datetime, timezone

from src.bm25_retrieve import load_chunks, build_index
from src.config import LLM_API_KEY, PROJECT_ROOT, kb_processed_dir, kb_reports_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path
from src.rag_answer import CHUNKS_PATH, answer_question
from src.rerank_retrieve import load_reranker
from src.retrieve import get_collection, load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

MANUAL_QUERIES_PATH = PROJECT_ROOT / "evals" / "manual_queries.json"
OUTPUT_PATH = PROJECT_ROOT / "evals" / "answer_eval_results.json"

SCHEMA_VERSION = 1
CONFIG = {"top_k": 5, "candidate_k": 20}

_PARSER: argparse.ArgumentParser | None = None

EMPTY_ANNOTATION = {
    "grounded": None,
    "completeness": None,
    "usefulness": None,
    "notes": "",
}


def parse_args() -> argparse.Namespace:
    global _PARSER
    parser = argparse.ArgumentParser(
        description="Generate answer evaluation dataset from manual queries",
    )
    _PARSER = parser
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing answer_eval_results.json",
    )
    parser.add_argument(
        "--kb",
        type=str,
        default=None,
        help="Knowledge base config name (e.g. 'demo')",
    )
    return parser.parse_args()


def load_manual_queries() -> list[dict]:
    if not MANUAL_QUERIES_PATH.exists():
        logger.error("Manual queries file not found: %s", MANUAL_QUERIES_PATH)
        sys.exit(1)
    with open(MANUAL_QUERIES_PATH, encoding="utf-8") as f:
        return json.load(f)


def check_api_key() -> None:
    if not LLM_API_KEY:
        logger.error(
            "LLM_API_KEY is not set. "
            "Create a .env file with LLM_API_KEY=your_key"
        )
        sys.exit(1)


def process_query(
    q: dict,
    *,
    collection,
    model,
    bm25,
    bm25_chunks,
    reranker,
) -> dict:
    try:
        result = answer_question(
            question=q["query"],
            top_k=CONFIG["top_k"],
            candidate_k=CONFIG["candidate_k"],
            include_context=False,
            collection=collection,
            model=model,
            bm25=bm25,
            bm25_chunks=bm25_chunks,
            reranker=reranker,
        )
        record = {
            "id": q["id"],
            "category": q["category"],
            "query": q["query"],
            "expected_source_ids": q["expected_source_ids"],
            "answer": result["answer"],
            "answer_length_chars": len(result["answer"]),
            "source_count": len(result["sources"]),
            "sources": result["sources"],
            "annotation": dict(EMPTY_ANNOTATION),
            "error": None,
        }
        return record
    except Exception as e:
        logger.warning("Query %s failed: %s", q["id"], e)
        return {
            "id": q["id"],
            "category": q["category"],
            "query": q["query"],
            "expected_source_ids": q["expected_source_ids"],
            "answer": None,
            "answer_length_chars": 0,
            "source_count": 0,
            "sources": [],
            "annotation": dict(EMPTY_ANNOTATION),
            "error": str(e),
        }


def main() -> None:
    args = parse_args()

    output_path = OUTPUT_PATH
    chunks_path = CHUNKS_PATH
    kb_id = None
    if args.kb:
        try:
            kb_path = resolve_knowledge_base_path(kb_name=args.kb)
        except FileNotFoundError as exc:
            _PARSER.error(str(exc))
        kb = load_knowledge_base(kb_path)
        kb_id = kb["id"]
        chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"
        output_path = kb_reports_dir(kb_id) / "answer_eval_results.json"

    check_api_key()

    if output_path.exists() and not args.force:
        logger.error(
            "%s already exists. Use --force to overwrite.", output_path
        )
        sys.exit(1)

    queries = load_manual_queries()
    logger.info("Loaded %d manual queries", len(queries))

    logger.info("Connecting to ChromaDB ...")
    collection = get_collection(kb_id=kb_id)
    logger.info("Loading embedding model ...")
    model = load_model()
    logger.info("Loading chunks from %s ...", chunks_path)
    chunks = load_chunks(chunks_path)
    logger.info("Building BM25 index ...")
    bm25, bm25_chunks = build_index(chunks)
    logger.info("Loading reranker ...")
    reranker = load_reranker()

    results = []
    for q in queries:
        logger.info("Processing query %s: %s", q["id"], q["query"][:80])
        record = process_query(
            q,
            collection=collection,
            model=model,
            bm25=bm25,
            bm25_chunks=bm25_chunks,
            reranker=reranker,
        )
        results.append(record)

    completed = sum(1 for r in results if r["error"] is None)
    errors = sum(1 for r in results if r["error"] is not None)

    output = {
        "schema_version": SCHEMA_VERSION,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "config": dict(CONFIG),
        "queries": results,
        "summary": {
            "total": len(results),
            "completed": completed,
            "errors": errors,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(results)} queries to {output_path}")
    print(f"  Completed: {completed}")
    print(f"  Errors:    {errors}")
    print()
    print("Reminder: edit the annotation fields manually in the JSON file")
    print("before using in Streamlit.")


if __name__ == "__main__":
    main()
