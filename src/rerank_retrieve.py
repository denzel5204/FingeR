import argparse
import logging
import sys

from sentence_transformers import CrossEncoder

from src.bm25_retrieve import load_chunks, build_index, search as bm25_search
from src.config import DATA_PROCESSED_DIR, RERANKER_MODEL, kb_processed_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path
from src.hybrid_retrieve import rrf_merge
from src.retrieve import get_collection, load_model, search as dense_search, normalize_dense_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.jsonl"
PREVIEW_CHARS = 200

_PARSER: argparse.ArgumentParser | None = None


def load_reranker() -> CrossEncoder:
    logger.info("Loading reranker model %s ...", RERANKER_MODEL)
    model = CrossEncoder(RERANKER_MODEL)
    logger.info("Reranker loaded")
    return model


def rerank(query: str, candidates: list[dict], top_k: int, reranker=None) -> list[dict]:
    if reranker is None:
        reranker = load_reranker()

    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs, show_progress_bar=False)

    enriched = []
    for c, score in zip(candidates, scores):
        enriched.append({
            "reranker_score": round(float(score), 4),
            "hybrid_rank": c["rank"],
            "rrf_score": c.get("rrf_score"),
            "dense_rank": c.get("dense_rank"),
            "bm25_rank": c.get("bm25_rank"),
            "chunk_id": c["chunk_id"],
            "source_id": c["source_id"],
            "title": c["title"],
            "url": c["url"],
            "text": c["text"],
        })

    enriched.sort(key=lambda x: -x["reranker_score"])

    results = []
    for final_rank, item in enumerate(enriched[:top_k], start=1):
        item["rank"] = final_rank
        results.append(item)

    return results


def print_results(results, query: str, full_text: bool) -> None:
    print(f"\nQuery: {query}")
    print(f"Results: {len(results)}\n")

    separator = "\n" + "━" * 70

    for r in results:
        print(separator)
        print(f"Rank {r['rank']}  | Reranker score: {r['reranker_score']:.4f}")
        print(f"  hybrid_rank={r['hybrid_rank']}")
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
        description="Cross-encoder reranking over hybrid retrieval candidates",
    )
    _PARSER = parser
    parser.add_argument("query", type=str, help="Search query")
    parser.add_argument("--top-k", type=int, default=5, help="Final results (default: 5)")
    parser.add_argument("--candidate-k", type=int, default=20, help="Candidate pool from hybrid (default: 20)")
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
        print("Usage: python -m src.rerank_retrieve \"query\" [options]")
        sys.exit(1)

    logger.info("Query: %s", query)
    logger.info("Top-K: %d | Candidate-K: %d", args.top_k, args.candidate_k)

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

    candidates = rrf_merge(
        dense_items, bm25_items,
        top_k=args.candidate_k,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0,
    )
    logger.info("Hybrid returned %d candidate(s)", len(candidates))

    reranker = load_reranker()
    results = rerank(query, candidates, args.top_k, reranker=reranker)

    logger.info("Reranked returned %d result(s)", len(results))
    print_results(results, query, args.full_text)

    logger.info("Done")


if __name__ == "__main__":
    main()
