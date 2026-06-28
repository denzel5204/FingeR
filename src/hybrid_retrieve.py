import argparse
import logging
import sys

from src.bm25_retrieve import load_chunks, build_index, search as bm25_search
from src.config import DATA_PROCESSED_DIR, kb_processed_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path
from src.retrieve import get_collection, load_model, search as dense_search, normalize_dense_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.jsonl"
PREVIEW_CHARS = 200

_PARSER: argparse.ArgumentParser | None = None


def rrf_merge(dense_items, bm25_items, top_k, rrf_k=60,
              dense_weight=1.0, bm25_weight=1.0):
    scores = {}
    dense_rank = {}
    bm25_rank = {}
    item_map = {}

    for it in dense_items:
        cid = it["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + dense_weight / (rrf_k + it["rank"])
        dense_rank[cid] = it["rank"]
        item_map[cid] = it

    for it in bm25_items:
        cid = it["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + bm25_weight / (rrf_k + it["rank"])
        bm25_rank[cid] = it["rank"]
        if cid not in item_map:
            item_map[cid] = it

    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]

    results = []
    for final_rank, (cid, score) in enumerate(ranked, start=1):
        src = item_map[cid]
        results.append({
            "rank": final_rank,
            "rrf_score": round(score, 4),
            "dense_rank": dense_rank.get(cid),
            "bm25_rank": bm25_rank.get(cid),
            "chunk_id": cid,
            "source_id": src["source_id"],
            "title": src["title"],
            "url": src["url"],
            "text": src.get("text", ""),
        })
    return results


def print_results(results, query: str, full_text: bool) -> None:
    print(f"\nQuery: {query}")
    print(f"Results: {len(results)}\n")

    separator = "\n" + "━" * 70

    for r in results:
        print(separator)
        print(f"Rank {r['rank']}  | RRF score: {r['rrf_score']:.4f}")
        dense_str = str(r["dense_rank"]) if r["dense_rank"] is not None else "—"
        bm25_str = str(r["bm25_rank"]) if r["bm25_rank"] is not None else "—"
        print(f"  dense_rank={dense_str}  bm25_rank={bm25_str}")
        print(f"  chunk_id: {r['chunk_id']}")
        print(f"  source_id: {r['source_id']}")
        print(f"  title:    {r['title']}")
        print(f"  url:      {r['url']}")

        if full_text:
            text = r["text"]
        else:
            text = (
                r["text"][:PREVIEW_CHARS].rsplit(" ", 1)[0]
                if len(r["text"]) > PREVIEW_CHARS
                else r["text"]
            )
            if len(r["text"]) > PREVIEW_CHARS:
                text += " ..."

        print(f"  text:\n{text}\n")


def parse_args() -> argparse.Namespace:
    global _PARSER
    parser = argparse.ArgumentParser(
        description="Hybrid dense+BM25 retrieval with weighted RRF",
    )
    _PARSER = parser
    parser.add_argument("query", type=str, help="Search query")
    parser.add_argument("--top-k", type=int, default=5, help="Final results (default: 5)")
    parser.add_argument("--candidate-k", type=int, default=10, help="Candidate pool per system (default: 10)")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF constant (default: 60)")
    parser.add_argument("--dense-weight", type=float, default=1.0, help="Dense RRF weight (default: 1.0)")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="BM25 RRF weight (default: 1.0)")
    parser.add_argument("--full-text", action="store_true", help="Print full chunk text")
    parser.add_argument(
        "--kb",
        type=str,
        default=None,
        help="Knowledge base config name (e.g. 'demo') — uses KB-scoped chunks/vectorstore",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    query = args.query.strip()
    if not query:
        logger.error("Query is empty.")
        print("Usage: python -m src.hybrid_retrieve \"query\" [options]")
        sys.exit(1)

    logger.info("Query: %s", query)
    logger.info("Top-K: %d | Candidate-K: %d | RRF-K: %d", args.top_k, args.candidate_k, args.rrf_k)
    logger.info("Weights: dense=%.2f, bm25=%.2f", args.dense_weight, args.bm25_weight)

    kb_id = None
    chunks_path = CHUNKS_PATH
    if args.kb:
        try:
            kb_path = resolve_knowledge_base_path(kb_name=args.kb)
        except FileNotFoundError as exc:
            _PARSER.error(str(exc))
        kb = load_knowledge_base(kb_path)
        kb_id = kb["id"]
        chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"

    collection = get_collection(kb_id=kb_id)
    model = load_model()

    raw_results = dense_search(collection, model, query, args.candidate_k)
    dense_items = normalize_dense_results(raw_results)
    logger.info("Dense returned %d candidate(s)", len(dense_items))

    chunks = load_chunks(chunks_path)
    bm25, bm25_chunks = build_index(chunks)
    bm25_items = bm25_search(bm25, bm25_chunks, query, args.candidate_k)
    logger.info("BM25 returned %d candidate(s)", len(bm25_items))

    merged = rrf_merge(
        dense_items, bm25_items,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        dense_weight=args.dense_weight,
        bm25_weight=args.bm25_weight,
    )

    logger.info("Hybrid returned %d result(s)", len(merged))
    print_results(merged, query, args.full_text)

    logger.info("Done")


if __name__ == "__main__":
    main()
