import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import kb_reports_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path
from src.retrieve import get_collection, load_model, search

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

QUERIES_PATH = Path("evals/manual_queries.json")
RESULTS_PATH = Path("evals/retrieval_eval_results.json")
TOP_K = 5

_PARSER: argparse.ArgumentParser | None = None


def load_queries(path: Path) -> list[dict]:
    if not path.exists():
        logger.error("Queries file not found: %s", path)
        sys.exit(1)
    with path.open("r", encoding="utf-8") as f:
        queries = json.load(f)
    if not queries:
        logger.warning("No queries found in %s", path)
        sys.exit(0)
    return queries


def evaluate_query(collection, model, q_item: dict, top_k: int) -> dict:
    qid = q_item["id"]
    query_text = q_item["query"]
    expected = set(q_item["expected_source_ids"])

    results = search(collection, model, query_text, top_k)

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    first_relevant_rank = None
    top_5 = []

    for rank, (chunk_id, doc, meta, dist) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        source_id = meta.get("source_id", "")
        similarity = 1 / (1 + dist)

        top_5.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "source_id": source_id,
            "title": meta.get("title"),
            "url": meta.get("url"),
            "distance": round(dist, 4),
            "similarity": round(similarity, 4),
            "text_preview": doc[:200],
        })

        if first_relevant_rank is None and source_id in expected:
            first_relevant_rank = rank

    reciprocal_rank = (
        round(1.0 / first_relevant_rank, 4) if first_relevant_rank is not None else 0.0
    )

    return {
        "id": qid,
        "category": q_item.get("category"),
        "query": query_text,
        "expected_source_ids": list(expected),
        "first_relevant_rank": first_relevant_rank,
        "reciprocal_rank": reciprocal_rank,
        "hit_at_1": first_relevant_rank == 1,
        "hit_at_3": first_relevant_rank is not None and first_relevant_rank <= 3,
        "hit_at_5": first_relevant_rank is not None and first_relevant_rank <= 5,
        "top_5": top_5,
    }


def compute_metrics(query_results: list[dict]) -> dict:
    total = len(query_results)

    hit_at_1 = sum(1 for qr in query_results if qr["hit_at_1"])
    hit_at_3 = sum(1 for qr in query_results if qr["hit_at_3"])
    hit_at_5 = sum(1 for qr in query_results if qr["hit_at_5"])
    mrr = round(sum(qr["reciprocal_rank"] for qr in query_results) / total, 4)

    relevant_ranks = [
        qr["first_relevant_rank"]
        for qr in query_results
        if qr["first_relevant_rank"] is not None
    ]
    mean_first_relevant_rank = (
        round(sum(relevant_ranks) / len(relevant_ranks), 2) if relevant_ranks else None
    )

    return {
        "total_queries": total,
        "hit_at_1": round(hit_at_1 / total, 4),
        "hit_at_3": round(hit_at_3 / total, 4),
        "hit_at_5": round(hit_at_5 / total, 4),
        "mrr": mrr,
        "mean_first_relevant_rank": mean_first_relevant_rank,
        "queries_with_hits": len(relevant_ranks),
    }


def print_summary(metrics: dict) -> None:
    sep = "=" * 52
    print(f"\n{sep}")
    print("  RETRIEVAL EVALUATION SUMMARY")
    print(sep)
    print(f"  Total queries            : {metrics['total_queries']}")
    print(f"  Queries with hits        : {metrics['queries_with_hits']}")
    print(f"  Hit@1                    : {metrics['hit_at_1']:.4f}")
    print(f"  Hit@3                    : {metrics['hit_at_3']:.4f}")
    print(f"  Hit@5                    : {metrics['hit_at_5']:.4f}")
    print(f"  MRR                      : {metrics['mrr']:.4f}")

    mf = metrics["mean_first_relevant_rank"]
    if mf is not None:
        print(f"  Mean first relevant rank : {mf:.2f}")
    else:
        print("  Mean first relevant rank : N/A (no hits)")

    print(sep + "\n")


def parse_args() -> argparse.Namespace:
    global _PARSER
    parser = argparse.ArgumentParser(
        description="Dense retrieval evaluation",
    )
    _PARSER = parser
    parser.add_argument(
        "--kb",
        type=str,
        default=None,
        help="Knowledge base config name (e.g. 'demo')",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results_path = RESULTS_PATH
    kb_id = None
    if args.kb:
        try:
            kb_path = resolve_knowledge_base_path(kb_name=args.kb)
        except FileNotFoundError as exc:
            _PARSER.error(str(exc))
        kb = load_knowledge_base(kb_path)
        kb_id = kb["id"]
        results_path = kb_reports_dir(kb_id) / "retrieval_eval_results.json"

    logger.info("Starting retrieval evaluation")

    queries = load_queries(QUERIES_PATH)
    logger.info("Loaded %d queries from %s", len(queries), QUERIES_PATH)

    collection = get_collection(kb_id=kb_id)
    model = load_model()

    query_results = []
    for q_item in queries:
        logger.info(
            "Evaluating %s [%s] — %s",
            q_item["id"],
            q_item.get("category", "?"),
            q_item["query"][:60],
        )
        qr = evaluate_query(collection, model, q_item, TOP_K)
        query_results.append(qr)

        status = (
            f"hit@{qr['first_relevant_rank']}"
            if qr["first_relevant_rank"] is not None
            else "miss"
        )
        logger.info("  → %s", status)

    metrics = compute_metrics(query_results)

    output = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "embedding_model": "deepvk/USER-bge-m3",
            "collection": "finreg_chunks",
            "top_k": TOP_K,
        },
        "metrics": metrics,
        "queries": query_results,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Results saved to %s", results_path)

    print_summary(metrics)

    logger.info("Done")
    sys.exit(0)


if __name__ == "__main__":
    main()
