import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import kb_processed_dir, kb_reports_dir
from src.document_processing import ParsedDocument
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHUNK_SIZE = 2000
CHUNK_OVERLAP = 250
MIN_CHUNK_SIZE = 300


def read_documents(processed_dir: Path) -> list[dict]:
    path = processed_dir / "documents.jsonl"
    if not path.exists():
        logger.error("documents.jsonl not found at %s", path)
        sys.exit(1)

    docs = []
    for line in path.read_text(encoding="utf-8").strip().splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        if doc.get("status") == "parsed":
            docs.append(doc)

    if not docs:
        logger.warning("No parsed documents found in documents.jsonl")
        sys.exit(0)

    return docs


def _get_overlap(text: str) -> str:
    if len(text) <= CHUNK_OVERLAP:
        return ""
    return text[-CHUNK_OVERLAP:]


def _split_long_text(text: str) -> list[str]:
    pieces = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        if end >= len(text):
            pieces.append(text[start:])
            break
        space = text.rfind(" ", start, end)
        if space > start:
            end = space
        pieces.append(text[start:end])
        start = end
    return pieces


def chunk_text(text: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return []

    chunks = []
    buf = []
    new_size = 0

    def flush():
        nonlocal buf, new_size
        if not buf:
            return
        chunk = "\n\n".join(buf)
        chunks.append(chunk)
        overlap = _get_overlap(chunk)
        buf = [overlap] if overlap else []
        new_size = len(overlap) if overlap else 0

    for para in paragraphs:
        para_size = len(para)

        if new_size + para_size > CHUNK_SIZE:
            flush()

        if para_size > CHUNK_SIZE:
            pieces = _split_long_text(para)
            for i, piece in enumerate(pieces):
                if i > 0:
                    flush()
                buf.append(piece)
                new_size += len(piece)
        else:
            buf.append(para)
            new_size += para_size

    if buf:
        chunks.append("\n\n".join(buf))

    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK_SIZE:
        last = chunks.pop()
        chunks[-1] = chunks[-1] + "\n\n" + last

    return chunks


def chunk_parsed_document(doc: ParsedDocument, kb_id: str, created_at: str | None = None) -> list[dict]:
    if created_at is None:
        created_at = datetime.now(timezone.utc).isoformat()

    text = doc.text
    if not text:
        return []

    raw_chunks = chunk_text(text)
    if not raw_chunks:
        return []

    n = len(raw_chunks)
    chunks = []
    for idx, chunk_text_content in enumerate(raw_chunks):
        hash_input = f"{kb_id}|{doc.source_path}|{idx}|{chunk_text_content}"
        hash_suffix = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:12]
        safe_name = doc.filename.replace(" ", "_")
        chunk_id = f"{safe_name}__chunk_{idx:04d}__{hash_suffix}"

        chunks.append({
            "chunk_id": chunk_id,
            "document_id": doc.filename,
            "source_id": doc.filename,
            "kb_id": kb_id,
            "filename": doc.filename,
            "document_title": doc.title,
            "source_path": doc.source_path,
            "title": doc.title,
            "url": doc.extra.get("source_url"),
            "doc_type": doc.parser,
            "category": "uploaded",
            "year": None,
            "quarter": None,
            "chunk_index": idx,
            "n_chunks": n,
            "total_chunks": n,
            "text": chunk_text_content,
            "text_length": len(chunk_text_content),
            "chunk_size_chars": CHUNK_SIZE,
            "chunk_overlap_chars": CHUNK_OVERLAP,
            "created_at": created_at,
            "status": "chunked",
            "error": None,
        })
    return chunks


def chunk_document(doc: dict, created_at: str) -> list[dict]:
    text = doc.get("text", "")
    if not text:
        return []

    raw_chunks = chunk_text(text)
    if not raw_chunks:
        return []

    n = len(raw_chunks)
    chunks = []
    for idx, chunk_text_content in enumerate(raw_chunks):
        chunks.append({
            "chunk_id": f'{doc["source_id"]}__chunk_{idx:04d}',
            "document_id": doc.get("source_id"),
            "source_id": doc.get("source_id"),
            "title": doc.get("title"),
            "url": doc.get("url"),
            "doc_type": doc.get("doc_type"),
            "category": doc.get("category"),
            "year": doc.get("year"),
            "quarter": doc.get("quarter"),
            "chunk_index": idx,
            "n_chunks": n,
            "text": chunk_text_content,
            "text_length": len(chunk_text_content),
            "chunk_size_chars": CHUNK_SIZE,
            "chunk_overlap_chars": CHUNK_OVERLAP,
            "created_at": created_at,
            "status": "chunked",
            "error": None,
        })
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunk processed documents into chunks"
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
    kb_id = kb["id"]
    processed_dir = kb_processed_dir(kb_id)
    reports_dir = kb_reports_dir(kb_id)

    logger.info("Starting chunking for KB: %s", kb_id)
    logger.info("Processed dir: %s", processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    created_at = datetime.now(timezone.utc).isoformat()
    documents = read_documents(processed_dir)
    logger.info("Loaded %d parsed document(s)", len(documents))

    all_chunks = []
    per_doc = []
    chunked_count = 0
    failed_count = 0

    for doc in documents:
        sid = doc.get("source_id", "?")
        try:
            doc_chunks = chunk_document(doc, created_at)
        except Exception as e:
            logger.error("Failed  %s — %s", sid, e)
            per_doc.append({
                "source_id": sid,
                "status": "failed",
                "n_chunks": 0,
                "text_length": len(doc.get("text", "")),
                "error": str(e),
            })
            failed_count += 1
            continue

        if not doc_chunks:
            logger.warning("No chunks for %s", sid)
            per_doc.append({
                "source_id": sid,
                "status": "failed",
                "n_chunks": 0,
                "text_length": len(doc.get("text", "")),
                "error": "No chunks produced",
            })
            failed_count += 1
            continue

        all_chunks.extend(doc_chunks)
        chunked_count += 1
        per_doc.append({
            "source_id": sid,
            "status": "chunked",
            "n_chunks": len(doc_chunks),
            "text_length": len(doc.get("text", "")),
            "error": None,
        })
        logger.info(
            "Chunked %s — %d chunks, %d total chars",
            sid,
            len(doc_chunks),
            sum(c["text_length"] for c in doc_chunks),
        )

    chunks_path = processed_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    report = {
        "run_at": created_at,
        "total_documents": len(documents),
        "chunked_documents": chunked_count,
        "failed_documents": failed_count,
        "total_chunks": len(all_chunks),
        "documents": per_doc,
    }

    report_path = reports_dir / "chunk_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "Done — docs_chunked=%d, docs_failed=%d, total_chunks=%d",
        chunked_count,
        failed_count,
        len(all_chunks),
    )

    if len(all_chunks) == 0:
        logger.error("No chunks produced — exiting with code 1")
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
