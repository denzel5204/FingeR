import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.bm25_retrieve import load_chunks, build_index, search as bm25_search
from src.config import DATA_PROCESSED_DIR, kb_processed_dir, kb_reports_dir
from src.eval_retrieval import compute_metrics, load_queries, print_summary
from src.hybrid_retrieve import rrf_merge
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path
from src.rerank_retrieve import load_reranker, rerank
from src.retrieve import get_collection, load_model, search as dense_search, normalize_dense_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

QUERIES_PATH = Path("evals/manual_queries.json")
RESULTS_PATH = Path("evals/rerank_eval_results.json")
DENSE_RESULTS_PATH = Path("evals/retrieval_eval_results.json")
BM25_RESULTS_PATH = Path("evals/bm25_eval_results.json")
HYBRID_RESULTS_PATH = Path("evals/hybrid_eval_results.json")
CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.jsonl"
TOP_K = 5
CANDIDATE_K = 20
RRF_K = 60

_PARSER: argparse.ArgumentParser | None = None


def evaluate_query(dense_collection, model, bm25, bm25_chunks, reranker,
                   q_item: dict, top_k: int) -> dict:
    qid = q_item["id"]
    query_text = q_item["query"]
    expected = set(q_item["expected_source_ids"])

    raw_results = dense_search(dense_collection, model, query_text, CANDIDATE_K)
    dense_items = normalize_dense_results(raw_results)

    bm25_items = bm25_search(bm25, bm25_chunks, query_text, CANDIDATE_K)

    candidates = rrf_merge(
        dense_items, bm25_items,
        top_k=CANDIDATE_K,
        rrf_k=RRF_K,
        dense_weight=1.0,
        bm25_weight=1.0,
    )

    reranked = rerank(query_text, candidates, top_k, reranker=reranker)

    first_relevant_rank = None
    top_results = []

    for r in reranked:
        source_id = r["source_id"]
        top_results.append({
            "rank": r["rank"],
            "reranker_score": r["reranker_score"],
            "hybrid_rank": r["hybrid_rank"],
            "rrf_score": r.get("rrf_score"),
            "dense_rank": r.get("dense_rank"),
            "bm25_rank": r.get("bm25_rank"),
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


def parse_args() -> argparse.Namespace:
    global _PARSER
    parser = argparse.ArgumentParser(
        description="Reranker retrieval evaluation",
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

    chunks_path = CHUNKS_PATH
    results_path = RESULTS_PATH
    dense_results_path = DENSE_RESULTS_PATH
    bm25_results_path = BM25_RESULTS_PATH
    hybrid_results_path = HYBRID_RESULTS_PATH
    kb_id = None
    if args.kb:
        try:
            kb_path = resolve_knowledge_base_path(kb_name=args.kb)
        except FileNotFoundError as exc:
            _PARSER.error(str(exc))
        kb = load_knowledge_base(kb_path)
        kb_id = kb["id"]
        chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"
        reports_dir = kb_reports_dir(kb_id)
        results_path = reports_dir / "rerank_eval_results.json"
        dense_results_path = reports_dir / "retrieval_eval_results.json"
        bm25_results_path = reports_dir / "bm25_eval_results.json"
        hybrid_results_path = reports_dir / "hybrid_eval_results.json"

    logger.info("Starting reranker evaluation")

    queries = load_queries(QUERIES_PATH)
    logger.info("Loaded %d queries from %s", len(queries), QUERIES_PATH)

    dense_collection = get_collection(kb_id=kb_id)
    model = load_model()

    chunks = load_chunks(chunks_path)
    bm25, bm25_chunks = build_index(chunks)

    reranker = load_reranker()

    query_results = []
    for q_item in queries:
        logger.info(
            "Evaluating %s [%s] — %s",
            q_item["id"],
            q_item.get("category", "?"),
            q_item["query"][:60],
        )
        qr = evaluate_query(
            dense_collection, model, bm25, bm25_chunks, reranker, q_item, TOP_K,
        )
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
            "method": "hybrid_rrf_then_rerank",
            "reranker_model": "BAAI/bge-reranker-v2-m3",
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "rrf_k": RRF_K,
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

    print()
    print("=" * 52)
    print("  RERANKED RETRIEVAL EVALUATION SUMMARY")
    print_summary(metrics)

    dense_metrics = load_metrics(dense_results_path, "Dense")
    bm25_metrics = load_metrics(bm25_results_path, "BM25")
    hybrid_metrics = load_metrics(hybrid_results_path, "Hybrid")

    print_comparison(
        hybrid_metrics=hybrid_metrics,
        rerank_metrics=metrics,
        dense_metrics=dense_metrics,
        bm25_metrics=bm25_metrics,
    )

    logger.info("Done")
    sys.exit(0)


if __name__ == "__main__":
    main()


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


def print_comparison(hybrid_metrics: dict | None, rerank_metrics: dict,
                     dense_metrics: dict | None,
                     bm25_metrics: dict | None) -> None:
    sep = "=" * 80
    print(sep)
    print("  DENSE vs BM25 vs HYBRID vs RERANKED COMPARISON")
    print(sep)

    cols = [
        ("Metric", 28),
        ("Dense", 12),
        ("BM25", 12),
        ("Hybrid", 12),
        ("Reranked", 12),
    ]
    header = "  " + "".join(f"{label:<{width}}" for label, width in cols)
    print(header)
    print("  " + "-" * (sum(w for _, w in cols)))

    rows = [
        ("hit_at_1", "Hit@1"),
        ("hit_at_3", "Hit@3"),
        ("hit_at_5", "Hit@5"),
        ("mrr", "MRR"),
    ]

    sources = [
        ("Dense", dense_metrics),
        ("BM25", bm25_metrics),
        ("Hybrid", hybrid_metrics),
        ("Reranked", rerank_metrics),
    ]

    for key, label in rows:
        parts = [f"{label:<28}"]
        for src_name, m in sources:
            v = m.get(key, "N/A") if m else "—"
            s = f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
            parts.append(f"{s:<12}")
        print("  " + "".join(parts))

    mfr_key = "mean_first_relevant_rank"

    def fmt_mfr(metrics_dict):
        if metrics_dict is None:
            return "—"
        v = metrics_dict.get(mfr_key)
        return f"{v:.2f}" if v is not None else "N/A"

    parts = [f"{'Mean first rel. rank':<28}"]
    for _, m in sources:
        parts.append(f"{fmt_mfr(m):<12}")
    print("  " + "".join(parts))

    print(sep + "\n")


def main() -> None:
    logger.info("Starting reranker evaluation")

    queries = load_queries(QUERIES_PATH)
    logger.info("Loaded %d queries from %s", len(queries), QUERIES_PATH)

    dense_collection = get_collection()
    model = load_model()

    chunks = load_chunks(CHUNKS_PATH)
    bm25, bm25_chunks = build_index(chunks)

    reranker = load_reranker()

    query_results = []
    for q_item in queries:
        logger.info(
            "Evaluating %s [%s] — %s",
            q_item["id"],
            q_item.get("category", "?"),
            q_item["query"][:60],
        )
        qr = evaluate_query(
            dense_collection, model, bm25, bm25_chunks, reranker, q_item, TOP_K,
        )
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
    print("  RERANKED RETRIEVAL EVALUATION SUMMARY")
    print_summary(metrics)

    dense_metrics = load_metrics(DENSE_RESULTS_PATH, "Dense")
    bm25_metrics = load_metrics(BM25_RESULTS_PATH, "BM25")
    hybrid_metrics = load_metrics(HYBRID_RESULTS_PATH, "Hybrid")

    print_comparison(
        hybrid_metrics=hybrid_metrics,
        rerank_metrics=metrics,
        dense_metrics=dense_metrics,
        bm25_metrics=bm25_metrics,
    )

    logger.info("Done")
    sys.exit(0)


if __name__ == "__main__":
    main()
