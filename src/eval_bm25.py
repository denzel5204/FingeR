import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.bm25_retrieve import tokenize, load_chunks, build_index
from src.config import DATA_PROCESSED_DIR
from src.eval_retrieval import compute_metrics, load_queries, print_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

QUERIES_PATH = Path("evals/manual_queries.json")
RESULTS_PATH = Path("evals/bm25_eval_results.json")
DENSE_RESULTS_PATH = Path("evals/retrieval_eval_results.json")
CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.jsonl"
TOP_K = 5


def evaluate_query(bm25, chunks, q_item: dict, top_k: int) -> dict:
    qid = q_item["id"]
    query_text = q_item["query"]
    expected = set(q_item["expected_source_ids"])

    query_tokens = tokenize(query_text)
    scores = bm25.get_scores(query_tokens)

    top_indices = sorted(
        range(len(scores)), key=lambda i: scores[i], reverse=True
    )[:top_k]

    first_relevant_rank = None
    top_results = []

    for rank, idx in enumerate(top_indices, start=1):
        chunk = chunks[idx]
        source_id = chunk["source_id"]

        top_results.append({
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "source_id": source_id,
            "title": chunk.get("title"),
            "url": chunk.get("url"),
            "score": round(float(scores[idx]), 4),
            "text_preview": chunk["text"][:200],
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
        "top_5": top_results,
    }


def save_results(query_results: list[dict], metrics: dict) -> None:
    output = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "method": "BM25Okapi",
            "tokenizer": "re.findall(r'\\w+', text.lower())",
            "corpus_size": len(load_chunks(CHUNKS_PATH)),
            "top_k": TOP_K,
        },
        "metrics": metrics,
        "queries": query_results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Results saved to %s", RESULTS_PATH)


def load_dense_metrics() -> dict | None:
    if not DENSE_RESULTS_PATH.exists():
        logger.info("Dense eval results not found at %s — skipping comparison", DENSE_RESULTS_PATH)
        return None
    try:
        with DENSE_RESULTS_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("metrics")
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Could not load dense metrics: %s", e)
        return None


def print_comparison(bm25_metrics: dict, dense_metrics: dict | None) -> None:
    if dense_metrics is None:
        return

    sep = "=" * 52
    print(sep)
    print("  DENSE vs BM25 COMPARISON")
    print(sep)
    print(f"  {'Metric':<28} {'Dense':<10} {'BM25':<10}")
    print("  " + "-" * 48)

    keys = [
        ("hit_at_1", "Hit@1"),
        ("hit_at_3", "Hit@3"),
        ("hit_at_5", "Hit@5"),
        ("mrr", "MRR"),
    ]

    for key, label in keys:
        d_val = dense_metrics.get(key, "N/A")
        b_val = bm25_metrics.get(key, "N/A")
        d_str = f"{d_val:.4f}" if isinstance(d_val, (int, float)) else str(d_val)
        b_str = f"{b_val:.4f}" if isinstance(b_val, (int, float)) else str(b_val)
        print(f"  {label:<28} {d_str:<10} {b_str:<10}")

    mfr = dense_metrics.get("mean_first_relevant_rank")
    d_mfr = f"{mfr:.2f}" if mfr is not None else "N/A"
    mfr = bm25_metrics.get("mean_first_relevant_rank")
    b_mfr = f"{mfr:.2f}" if mfr is not None else "N/A"
    print(f"  {'Mean first rel. rank':<28} {d_mfr:<10} {b_mfr:<10}")

    print(sep + "\n")


def main() -> None:
    logger.info("Starting BM25 evaluation")

    queries = load_queries(QUERIES_PATH)
    logger.info("Loaded %d queries from %s", len(queries), QUERIES_PATH)

    chunks = load_chunks(CHUNKS_PATH)
    bm25, chunks = build_index(chunks)

    query_results = []
    for q_item in queries:
        logger.info(
            "Evaluating %s [%s] — %s",
            q_item["id"],
            q_item.get("category", "?"),
            q_item["query"][:60],
        )
        qr = evaluate_query(bm25, chunks, q_item, TOP_K)
        query_results.append(qr)

        status = (
            f"hit@{qr['first_relevant_rank']}"
            if qr["first_relevant_rank"] is not None
            else "miss"
        )
        logger.info("  → %s", status)

    metrics = compute_metrics(query_results)
    save_results(query_results, metrics)

    print()
    print_summary(metrics)

    dense_metrics = load_dense_metrics()
    print_comparison(metrics, dense_metrics)

    logger.info("Done")
    sys.exit(0)


if __name__ == "__main__":
    main()
