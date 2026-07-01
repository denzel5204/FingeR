import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from src.chunk import chunk_parsed_document
from src.config import PROJECT_ROOT, kb_processed_dir, kb_raw_dir, kb_reports_dir
from src.document_processing import normalize_document, parse_file
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

USER_AGENT = (
    "FinRegCopilot/1.0 (Research project; "
    "+https://github.com/finreg-copilot/finreg-copilot)"
)
REQUEST_TIMEOUT = 30

SKIP_FILES = frozenset({".gitkeep", "Thumbs.db", ".DS_Store"})


def ensure_dirs(sources: list[dict], raw_dir: Path) -> None:
    categories = {s["category"] for s in sources}
    for cat in categories:
        (raw_dir / cat).mkdir(parents=True, exist_ok=True)


def source_path(source: dict, raw_dir: Path) -> Path:
    return raw_dir / source["category"] / f'{source["id"]}.{source["doc_type"]}'


def metadata_path(source: dict, raw_dir: Path) -> Path:
    return raw_dir / source["category"] / f'{source["id"]}.metadata.json'


def download_source(source: dict, raw_dir: Path) -> tuple[str, str | None]:
    path = source_path(source, raw_dir)
    if path.exists():
        logger.info("Skipped  %s — already exists", source["id"])
        return "skipped", None

    try:
        resp = requests.get(
            source["url"],
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()

        path.write_bytes(resp.content)
        logger.info("Downloaded %s — %s", source["id"], path)
        return "downloaded", None

    except requests.RequestException as e:
        logger.error("Failed    %s — %s", source["id"], e)
        return "failed", str(e)


def save_metadata(source: dict, status: str, raw_dir: Path, error: str | None = None) -> None:
    mpath = metadata_path(source, raw_dir)
    local = source_path(source, raw_dir)

    metadata = {
        "id": source["id"],
        "title": source["title"],
        "url": source["url"],
        "doc_type": source["doc_type"],
        "category": source["category"],
        "year": source["year"],
        "quarter": source["quarter"],
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "local_path": str(local.relative_to(PROJECT_ROOT)),
        "status": status,
        "error": error,
    }

    mpath.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    logger.debug("Metadata  %s — written", source["id"])


def discover_raw_files(raw_dir: Path) -> list[Path]:
    files = []
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name in SKIP_FILES:
            continue
        if p.suffix == ".json" and p.stem.endswith(".metadata"):
            continue
        files.append(p)
    return files


def _read_sidecar_meta(raw_dir: Path, filename: str) -> dict | None:
    meta_path = raw_dir / f"{filename}.metadata.json"
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def process_raw_files(kb_id: str, progress_callback: Callable[[dict], None] | None = None) -> tuple[list[dict], list[dict]]:
    raw_dir = kb_raw_dir(kb_id)
    processed_dir = kb_processed_dir(kb_id)
    processed_dir.mkdir(parents=True, exist_ok=True)

    file_paths = discover_raw_files(raw_dir)
    if not file_paths:
        logger.warning("No raw files found in %s", raw_dir)
        return [], []

    logger.info("Discovered %d raw file(s)", len(file_paths))

    all_chunks = []
    file_results = []
    created_at = datetime.now(timezone.utc).isoformat()
    total_files = len(file_paths)

    for i, fp in enumerate(file_paths):
        rel = fp.relative_to(PROJECT_ROOT).as_posix()

        if progress_callback:
            progress = (i / total_files) * 0.5
            progress_callback({
                "stage": "parse", "stage_label": "Парсинг документов",
                "progress": progress, "processed": i + 1, "total": total_files,
                "current_file": fp.name, "message": f"Обработка: {fp.name}",
            })

        doc = parse_file(fp)

        meta = _read_sidecar_meta(raw_dir, fp.name)
        if meta and meta.get("source_url"):
            doc.extra["source_url"] = meta["source_url"]

        if doc.status == "unsupported":
            file_results.append({
                "file": rel,
                "status": "unsupported",
                "chunks": 0,
                "parser": doc.parser,
                "error": doc.error,
            })
            logger.warning("Unsupported %s — %s", rel, doc.error)
            continue

        if doc.status == "parse_error":
            file_results.append({
                "file": rel,
                "status": "parse_error",
                "chunks": 0,
                "parser": doc.parser,
                "error": doc.error,
            })
            logger.error("Failed    %s — %s", rel, doc.error)
            continue

        doc = normalize_document(doc)

        if not doc.text.strip():
            file_results.append({
                "file": rel,
                "status": "empty_document",
                "chunks": 0,
                "parser": doc.parser,
                "error": "Empty text after parsing",
            })
            logger.warning("Empty     %s", rel)
            continue

        try:
            chunks = chunk_parsed_document(doc, kb_id, created_at)
        except Exception as e:
            file_results.append({
                "file": rel,
                "status": "chunk_error",
                "chunks": 0,
                "parser": doc.parser,
                "error": str(e),
            })
            logger.error("Chunk err %s — %s", rel, e)
            continue

        all_chunks.extend(chunks)
        file_results.append({
            "file": rel,
            "status": "processed",
            "chunks": len(chunks),
            "parser": doc.parser,
            "error": None,
            "ocr_used": doc.extra.get("ocr_used", False),
            "text_source": doc.extra.get("text_source", ""),
        })
        logger.info("Processed %s — %d chunks (%s)", rel, len(chunks), doc.parser)

    return all_chunks, file_results


def save_chunks(chunks: list[dict], kb_id: str) -> None:
    processed_dir = kb_processed_dir(kb_id)
    processed_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = processed_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    logger.info("Wrote %d chunks to %s", len(chunks), chunks_path)


def save_ingest_report(
    file_results: list[dict],
    total_chunks: int,
    duration: float,
    kb_id: str,
) -> None:
    reports_dir = kb_reports_dir(kb_id)
    reports_dir.mkdir(parents=True, exist_ok=True)

    processed = sum(1 for r in file_results if r["status"] == "processed")
    unsupported = sum(1 for r in file_results if r["status"] == "unsupported")
    failed = sum(
        1 for r in file_results if r["status"] in ("parse_error", "chunk_error")
    )
    empty = sum(1 for r in file_results if r["status"] == "empty_document")

    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "kb_id": kb_id,
        "total_files": len(file_results),
        "processed": processed,
        "skipped_unsupported": unsupported,
        "failed": failed,
        "empty_documents": empty,
        "total_chunks": total_chunks,
        "duration_seconds": round(duration, 2),
        "files": file_results,
    }

    report_path = reports_dir / "ingest_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Report saved to %s", report_path)


def ingest_kb(kb_id: str, progress_callback: Callable[[dict], None] | None = None) -> dict:
    """Process raw files for a knowledge base.

    Returns a summary dict with processing results.
    Raises RuntimeError if no chunks were produced when files existed.
    """
    kb_path = resolve_knowledge_base_path(kb_name=kb_id)
    kb = load_knowledge_base(kb_path)
    raw_dir = kb_raw_dir(kb_id)

    sources = kb.get("sources", [])
    if sources:
        logger.info("Downloading %d URL sources for KB: %s", len(sources), kb_id)
        ensure_dirs(sources, raw_dir)
        dl_results = []
        for source in sources:
            status, error = download_source(source, raw_dir)
            save_metadata(source, status, raw_dir, error)
            dl_results.append(status)
        downloaded = dl_results.count("downloaded")
        skipped = dl_results.count("skipped")
        failed = dl_results.count("failed")
        logger.info("Download done — downloaded=%d, skipped=%d, failed=%d", downloaded, skipped, failed)

    logger.info("Processing raw files for KB: %s", kb_id)
    t0 = time.time()
    all_chunks, file_results = process_raw_files(kb_id, progress_callback=progress_callback)
    duration = time.time() - t0

    if all_chunks:
        save_chunks(all_chunks, kb_id)
    else:
        logger.warning("No chunks produced")

    save_ingest_report(file_results, len(all_chunks), duration, kb_id)

    processed = sum(1 for r in file_results if r["status"] == "processed")
    failed_count = sum(1 for r in file_results if r["status"] in ("parse_error", "chunk_error"))
    unsupported_count = sum(1 for r in file_results if r["status"] == "unsupported")
    empty_count = sum(1 for r in file_results if r["status"] == "empty_document")

    logger.info(
        "Ingest done — processed=%d, failed=%d, total_chunks=%d",
        processed,
        failed_count,
        len(all_chunks),
    )

    if not all_chunks and file_results:
        raise RuntimeError("No chunks produced")

    return {
        "status": "ok",
        "total_chunks": len(all_chunks),
        "processed_files": processed,
        "failed_files": failed_count,
        "unsupported_files": unsupported_count,
        "empty_documents": empty_count,
        "duration_seconds": round(duration, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest sources and raw files for a knowledge base"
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
        ingest_kb(kb["id"])
    except RuntimeError as e:
        logger.error(str(e))
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
