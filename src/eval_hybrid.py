import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.bm25_retrieve import load_chunks, build_index, search as bm25_search
from src.config import DATA_PROCESSED_DIR
from src.eval_retrieval import compute_metrics, load_queries, print_summary
from src.hybrid_retrieve import rrf_merge
from src.retrieve import get_collection, load_model, search as dense_search, normalize_dense_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

QUERIES_PATH = Path("evals/manual_queries.json")
RESULTS_PATH = Path("evals/hybrid_eval_results.json")
DENSE_RESULTS_PATH = Path("evals/retrieval_eval_results.json")
BM25_RESULTS_PATH = Path("evals/bm25_eval_results.json")
CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.jsonl"
TOP_K = 5
CANDIDATE_K = 10
RRF_K = 60
DENSE_WEIGHT = 1.0
BM25_WEIGHT = 1.0


def evaluate_query(dense_collection, model, bm25, bm25_chunks, q_item: dict, top_k: int) -> dict:
    qid = q_item["id"]
    query_text = q_item["query"]
    expected = set(q_item["expected_source_ids"])

    raw_results = dense_search(dense_collection, model, query_text, CANDIDATE_K)
    dense_items = normalize_dense_results(raw_results)

    bm25_items = bm25_search(bm25, bm25_chunks, query_text, CANDIDATE_K)

    merged = rrf_merge(
        dense_items, bm25_items,
        top_k=top_k,
        rrf_k=RRF_K,
        dense_weight=DENSE_WEIGHT,
        bm25_weight=BM25_WEIGHT,
    )

    first_relevant_rank = None
    top_results = []

    for r in merged:
        source_id = r["source_id"]
        top_results.append({
            "rank": r["rank"],
            "rrf_score": r["rrf_score"],
            "dense_rank": r["dense_rank"],
            "bm25_rank": r["bm25_rank"],
            "chunk_id": r["chunk_id"],
            "source_id": source_id,
            "title": r["title"],
            "url": r["url"],
            "text_preview": r["text"][:200],
        })

        if first_relevant_rank is None and source_id in expected:
            first_relevant_rank = r["rank"]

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
            "method": "hybrid_rrf",
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "rrf_k": RRF_K,
            "dense_weight": DENSE_WEIGHT,
            "bm25_weight": BM25_WEIGHT,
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


def load_metrics(path: Path, label: str) -> dict | None:
    if not path.exists():
        logger.info("%s results not found at %s — skipping column", label, path)
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("metrics")
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Could not load %s metrics: %s", label, e)
        return None


def print_comparison(hybrid_metrics: dict,
                     dense_metrics: dict | None,
                     bm25_metrics: dict | None) -> None:
    sep = "=" * 64
    print(sep)
    print("  DENSE vs BM25 vs HYBRID COMPARISON")
    print(sep)

    cols = [("Metric", 28), ("Dense", 12), ("BM25", 12), ("Hybrid", 12)]
    header = "  " + "".join(f"{label:<{width}}" for label, width in cols)
    print(header)
    print("  " + "-" * (sum(w for _, w in cols)))

    rows = [
        ("hit_at_1", "Hit@1"),
        ("hit_at_3", "Hit@3"),
        ("hit_at_5", "Hit@5"),
        ("mrr", "MRR"),
    ]

    for key, label in rows:
        d_val = dense_metrics.get(key, "N/A") if dense_metrics else "—"
        b_val = bm25_metrics.get(key, "N/A") if bm25_metrics else "—"
        h_val = hybrid_metrics.get(key, "N/A")
        d_str = f"{d_val:.4f}" if isinstance(d_val, (int, float)) else str(d_val)
        b_str = f"{b_val:.4f}" if isinstance(b_val, (int, float)) else str(b_val)
        h_str = f"{h_val:.4f}" if isinstance(h_val, (int, float)) else str(h_val)
        print(f"  {label:<28} {d_str:<12} {b_str:<12} {h_str:<12}")

    mfr_key = "mean_first_relevant_rank"

    def fmt_mfr(metrics_dict):
        if metrics_dict is None:
            return "—"
        v = metrics_dict.get(mfr_key)
        return f"{v:.2f}" if v is not None else "N/A"

    d_mfr = fmt_mfr(dense_metrics)
    b_mfr = fmt_mfr(bm25_metrics)
    h_mfr = fmt_mfr(hybrid_metrics)
    print(f"  {'Mean first rel. rank':<28} {d_mfr:<12} {b_mfr:<12} {h_mfr:<12}")

    print(sep + "\n")


def main() -> None:
    logger.info("Starting hybrid retrieval evaluation")

    queries = load_queries(QUERIES_PATH)
    logger.info("Loaded %d queries from %s", len(queries), QUERIES_PATH)

    dense_collection = get_collection()
    model = load_model()

    chunks = load_chunks(CHUNKS_PATH)
    bm25, bm25_chunks = build_index(chunks)

    query_results = []
    for q_item in queries:
        logger.info(
            "Evaluating %s [%s] — %s",
            q_item["id"],
            q_item.get("category", "?"),
            q_item["query"][:60],
        )
        qr = evaluate_query(dense_collection, model, bm25, bm25_chunks, q_item, TOP_K)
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
    print("=" * 52)
    print("  HYBRID RETRIEVAL EVALUATION SUMMARY")
    print_summary(metrics)

    dense_metrics = load_metrics(DENSE_RESULTS_PATH, "Dense")
    bm25_metrics = load_metrics(BM25_RESULTS_PATH, "BM25")
    print_comparison(metrics, dense_metrics, bm25_metrics)

    logger.info("Done")
    sys.exit(0)


if __name__ == "__main__":
    main()
