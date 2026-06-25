import json
import logging
import sys
from datetime import datetime, timezone

import chromadb
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer

from src.config import DATA_PROCESSED_DIR, VECTORSTORE_DIR, EMBEDDING_MODEL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHROMA_COLLECTION = "finreg_chunks"
INPUT_FILE = DATA_PROCESSED_DIR / "chunks.jsonl"


def read_chunks(path) -> list[dict]:
    if not path.exists():
        logger.error("Input file not found: %s", path)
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

    return chunks


def sanitize_meta(value):
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def build_metadata(chunk: dict) -> dict:
    keys = [
        "document_id",
        "source_id",
        "title",
        "url",
        "doc_type",
        "category",
        "year",
        "quarter",
        "chunk_index",
        "n_chunks",
        "text_length",
        "chunk_size_chars",
        "chunk_overlap_chars",
        "created_at",
        "status",
        "error",
    ]
    meta = {}
    for k in keys:
        if k in chunk:
            meta[k] = sanitize_meta(chunk[k])
    return meta


def main() -> None:
    logger.info("Starting embedding index")
    logger.info("Model: %s", EMBEDDING_MODEL)
    logger.info("Input: %s", INPUT_FILE)
    logger.info("Vectorstore: %s", VECTORSTORE_DIR)

    chunks = read_chunks(INPUT_FILE)
    logger.info("Loaded %d chunk(s)", len(chunks))

    logger.info("Loading embedding model (may download on first run)...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info("Model loaded — device: %s", model.device)

    texts = [c["text"] for c in chunks]

    logger.info("Generating embeddings...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    logger.info("Generated %d embeddings, dim=%d", len(embeddings), embeddings.shape[1])

    ids = [c["chunk_id"] for c in chunks]
    metadatas = [build_metadata(c) for c in chunks]

    logger.info("Connecting to ChromaDB at %s", VECTORSTORE_DIR)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))

    try:
        client.delete_collection(CHROMA_COLLECTION)
        logger.info("Replaced existing collection '%s'", CHROMA_COLLECTION)
    except (ValueError, NotFoundError):
        logger.info("No existing collection '%s' — will create", CHROMA_COLLECTION)

    collection = client.create_collection(name=CHROMA_COLLECTION)

    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
        documents=texts,
    )
    logger.info("Added %d items to collection '%s'", len(ids), CHROMA_COLLECTION)

    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": EMBEDDING_MODEL,
        "collection_name": CHROMA_COLLECTION,
        "input_file": str(INPUT_FILE.relative_to(DATA_PROCESSED_DIR.parent)),
        "vectorstore_dir": str(VECTORSTORE_DIR),
        "total_chunks_loaded": len(chunks),
        "total_chunks_indexed": len(ids),
        "embedding_dimension": embeddings.shape[1],
        "failed_chunks": [],
    }

    report_path = DATA_PROCESSED_DIR / "embed_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Report saved to %s", report_path)

    logger.info("Done — %d chunks indexed in '%s'", len(ids), CHROMA_COLLECTION)
    sys.exit(0)


if __name__ == "__main__":
    main()
