import argparse
import logging
import sys
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer

from src.config import VECTORSTORE_DIR, EMBEDDING_MODEL, kb_vectorstore_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHROMA_COLLECTION = "finreg_chunks"
PREVIEW_CHARS = 200


_PARSER: argparse.ArgumentParser | None = None


def parse_args() -> argparse.Namespace:
    global _PARSER
    parser = argparse.ArgumentParser(
        description="Dense retrieval over Bank of Russia regulatory chunks",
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
        help="Knowledge base config name (e.g. 'demo') — uses KB-scoped vectorstore",
    )
    return parser.parse_args()


def get_collection(
    kb_id: str | None = None,
    vectorstore_dir: Path | None = None,
):
    if vectorstore_dir is not None:
        selected_vectorstore_dir = vectorstore_dir
    elif kb_id is not None:
        selected_vectorstore_dir = kb_vectorstore_dir(kb_id)
    else:
        selected_vectorstore_dir = VECTORSTORE_DIR

    logger.info("Connecting to ChromaDB at %s", selected_vectorstore_dir)
    client = chromadb.PersistentClient(path=str(selected_vectorstore_dir))
    try:
        collection = client.get_collection(CHROMA_COLLECTION)
    except NotFoundError:
        logger.error(
            "Collection '%s' not found in %s. Run python -m src.embed first.",
            CHROMA_COLLECTION,
            selected_vectorstore_dir,
        )
        sys.exit(1)

    count = collection.count()
    if count == 0:
        logger.error(
            "Collection '%s' is empty in %s. Run python -m src.embed first.",
            CHROMA_COLLECTION,
            selected_vectorstore_dir,
        )
        sys.exit(1)

    logger.info("Collection '%s' contains %d chunks", CHROMA_COLLECTION, count)
    return collection


def load_model():
    logger.info("Loading embedding model %s ...", EMBEDDING_MODEL)
    model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info("Model loaded — device: %s", model.device)
    return model


def search(collection, model, query: str, top_k: int):
    logger.info("Encoding query...")
    query_emb = model.encode([query], normalize_embeddings=True)

    logger.info("Querying Chroma...")
    results = collection.query(
        query_embeddings=query_emb.tolist(),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return results


def normalize_dense_results(results) -> list[dict]:
    items = []
    for rank, (chunk_id, doc, meta, dist) in enumerate(
        zip(results["ids"][0], results["documents"][0],
            results["metadatas"][0], results["distances"][0]),
        start=1,
    ):
        similarity = 1 / (1 + dist)
        items.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "source_id": meta.get("source_id", ""),
            "title": meta.get("title"),
            "url": meta.get("url"),
            "text": doc,
            "distance": round(dist, 4),
            "similarity": round(similarity, 4),
        })
    return items


def print_results(results, query: str, full_text: bool) -> None:
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print(f"\nQuery: {query}")
    print(f"Results: {len(documents)}\n")

    separator = "\n" + "━" * 70

    for rank, (chunk_id, doc, meta, dist) in enumerate(zip(ids, documents, metadatas, distances), start=1):
        similarity = 1 / (1 + dist)
        title = meta.get("title", "?")
        url = meta.get("url", "?")

        print(separator)
        print(f"Rank {rank}  | similarity: {similarity:.4f}  (distance: {dist:.4f})")
        print(f"  chunk_id: {chunk_id}")
        print(f"  title:    {title}")
        print(f"  url:      {url}")

        if full_text:
            text = doc
        else:
            text = doc[:PREVIEW_CHARS].rsplit(" ", 1)[0] if len(doc) > PREVIEW_CHARS else doc
            if len(doc) > PREVIEW_CHARS:
                text += " ..."

        print(f"  text:\n{text}\n")


def main() -> None:
    args = parse_args()

    query = args.query.strip()
    if not query:
        logger.error("Query is empty. Provide a non-empty search query.")
        print("Usage: python -m src.retrieve \"your query\" [--top-k 5] [--full-text]")
        sys.exit(1)

    logger.info("Query: %s", query)
    logger.info("Top-K: %d", args.top_k)

    kb_id = None
    if args.kb:
        try:
            kb_path = resolve_knowledge_base_path(kb_name=args.kb)
        except FileNotFoundError as exc:
            _PARSER.error(str(exc))
        kb = load_knowledge_base(kb_path)
        kb_id = kb["id"]

    collection = get_collection(kb_id=kb_id)
    model = load_model()
    results = search(collection, model, query, args.top_k)
    print_results(results, query, args.full_text)

    logger.info("Done")


if __name__ == "__main__":
    main()
