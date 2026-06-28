import argparse
import json
import logging
import re
import sys

from rank_bm25 import BM25Okapi

from src.config import DATA_PROCESSED_DIR, kb_processed_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.jsonl"
PREVIEW_CHARS = 200

_PARSER: argparse.ArgumentParser | None = None


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def load_chunks(path) -> list[dict]:
    if not path.exists():
        logger.error("Chunks file not found: %s", path)
        sys.exit(1)

    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            if chunk.get("status") == "chunked":
                chunks.append(chunk)

    if not chunks:
        logger.warning("No chunked documents found in %s", path)
        sys.exit(0)

    logger.info("Loaded %d chunk(s) from %s", len(chunks), path)
    return chunks


def build_index(chunks) -> tuple[BM25Okapi, list[dict]]:
    corpus = [c["text"] for c in chunks]
    tokenized_corpus = [tokenize(text) for text in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    logger.info("Built BM25 index with %d documents", len(chunks))
    return bm25, chunks


def search(bm25, chunks, query: str, top_k: int) -> list[dict]:
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    top_indices = sorted(
        range(len(scores)), key=lambda i: scores[i], reverse=True
    )[:top_k]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        chunk = chunks[idx]
        results.append({
            "rank": rank,
            "score": round(float(scores[idx]), 4),
            "chunk_id": chunk["chunk_id"],
            "source_id": chunk["source_id"],
            "title": chunk.get("title"),
            "url": chunk.get("url"),
            "text": chunk["text"],
            "text_preview": chunk["text"][:PREVIEW_CHARS],
        })
    return results


def print_results(results, query: str, full_text: bool) -> None:
    print(f"\nQuery: {query}")
    print(f"Results: {len(results)}\n")

    separator = "\n" + "━" * 70

    for r in results:
        print(separator)
        print(f"Rank {r['rank']}  | BM25 score: {r['score']:.4f}")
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
        description="BM25 lexical retrieval over Bank of Russia regulatory chunks",
    )
    _PARSER = parser
    parser.add_argument("query", type=str, help="Search query")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return (default: 5)",
    )
    parser.add_argument(
        "--full-text",
        action="store_true",
        help="Print full chunk text instead of preview",
    )
    parser.add_argument(
        "--kb",
        type=str,
        default=None,
        help="Knowledge base config name (e.g. 'demo') — uses KB-scoped chunks.jsonl",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    query = args.query.strip()
    if not query:
        logger.error("Query is empty.")
        print("Usage: python -m src.bm25_retrieve \"your query\" [--top-k 5] [--full-text]")
        sys.exit(1)

    logger.info("Query: %s", query)
    logger.info("Top-K: %d", args.top_k)

    if args.kb:
        try:
            kb_path = resolve_knowledge_base_path(kb_name=args.kb)
        except FileNotFoundError as exc:
            _PARSER.error(str(exc))
        kb = load_knowledge_base(kb_path)
        chunks_path = kb_processed_dir(kb["id"]) / "chunks.jsonl"
    else:
        chunks_path = CHUNKS_PATH

    chunks = load_chunks(chunks_path)
    bm25, chunks = build_index(chunks)
    results = search(bm25, chunks, query, args.top_k)
    print_results(results, query, args.full_text)

    logger.info("Done")


if __name__ == "__main__":
    main()
