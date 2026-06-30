import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import chromadb
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL, kb_processed_dir, kb_reports_dir, kb_vectorstore_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHROMA_COLLECTION = "finreg_chunks"


def read_chunks(path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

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


def embed_kb(kb_id: str, progress_callback: Callable[[dict], None] | None = None) -> dict:
    """Embed chunks for a knowledge base into the vectorstore.

    Returns a summary dict.
    Raises FileNotFoundError if chunks.jsonl does not exist.
    Returns status='skipped' if chunks.jsonl exists but contains no valid chunks.
    """
    processed_dir = kb_processed_dir(kb_id)
    reports_dir = kb_reports_dir(kb_id)
    vectorstore_dir = kb_vectorstore_dir(kb_id)
    input_file = processed_dir / "chunks.jsonl"

    logger.info("Starting embedding index for KB: %s", kb_id)
    logger.info("Model: %s", EMBEDDING_MODEL)
    logger.info("Input: %s", input_file)
    logger.info("Vectorstore: %s", vectorstore_dir)

    chunks = read_chunks(input_file)
    if not chunks:
        logger.warning("No chunks to embed for KB: %s", kb_id)
        return {"status": "skipped", "total_chunks": 0, "duration_seconds": 0}

    logger.info("Loaded %d chunk(s)", len(chunks))

    if progress_callback:
        progress_callback({
            "stage": "embed", "stage_label": "Создание эмбеддингов",
            "progress": 0.5, "processed": 0, "total": len(chunks),
            "current_file": None, "message": f"Загрузка модели эмбеддингов...",
        })

    logger.info("Loading embedding model (may download on first run)...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info("Model loaded — device: %s", model.device)

    texts = [c["text"] for c in chunks]

    t0 = time.time()
    logger.info("Generating embeddings...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    duration = time.time() - t0
    logger.info("Generated %d embeddings, dim=%d", len(embeddings), embeddings.shape[1])

    if progress_callback:
        progress_callback({
            "stage": "index", "stage_label": "Обновление векторной базы",
            "progress": 0.8, "processed": len(chunks), "total": len(chunks),
            "current_file": None, "message": f"Запись {len(chunks)} векторов в базу...",
        })

    ids = [c["chunk_id"] for c in chunks]
    metadatas = [build_metadata(c) for c in chunks]

    logger.info("Connecting to ChromaDB at %s", vectorstore_dir)
    vectorstore_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(vectorstore_dir))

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
        "input_file": str(input_file),
        "vectorstore_dir": str(vectorstore_dir),
        "total_chunks_loaded": len(chunks),
        "total_chunks_indexed": len(ids),
        "embedding_dimension": embeddings.shape[1],
        "failed_chunks": [],
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "embed_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Report saved to %s", report_path)

    logger.info("Done — %d chunks indexed in '%s'", len(ids), CHROMA_COLLECTION)

    return {
        "status": "ok",
        "total_chunks": len(chunks),
        "duration_seconds": round(duration, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed chunks into a vectorstore"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--kb",
        type=str,
        default=None,
        help="Name of a knowledge base config in config/knowledge_bases/ (e.g. 'demo')",
    )
    group.add_argument(
        "--kb-file",
        type=str,
        default=None,
        help="Direct path to a knowledge base JSON config file",
    )
    args = parser.parse_args()

    kb_file = Path(args.kb_file) if args.kb_file else None
    try:
        kb_path = resolve_knowledge_base_path(
            kb_name=args.kb,
            kb_file=kb_file,
        )
    except FileNotFoundError as exc:
        parser.error(str(exc))

    kb = load_knowledge_base(kb_path)
    try:
        embed_kb(kb["id"])
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
