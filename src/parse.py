import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

from src.config import DATA_RAW_DIR, DATA_PROCESSED_DIR, PROJECT_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

SKIP_FILES = {".gitkeep", "Thumbs.db", ".DS_Store"}


def discover_raw_files() -> list[Path]:
    files = []
    for path in sorted(DATA_RAW_DIR.rglob("*")):
        if not path.is_file():
            continue
        if path.name in SKIP_FILES:
            continue
        if path.suffix == ".json" and path.stem.endswith(".metadata"):
            continue
        files.append(path)
    return files


def load_metadata(raw_path: Path) -> dict | None:
    meta_path = raw_path.with_suffix(".metadata.json")
    if not meta_path.exists():
        logger.warning("Metadata not found for %s", raw_path.name)
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.error("Invalid metadata JSON for %s", raw_path.name)
        return None


def parse_html(content: bytes) -> str:
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +", " ", text)
    return text.strip()


def parse_pdf(content: bytes) -> str:
    import fitz

    doc = fitz.open(stream=content, filetype="pdf")
    pages = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    text = "\n\n".join(pages)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +", " ", text)
    return text.strip()


def process_document(raw_path: Path, meta: dict) -> dict:
    ext = raw_path.suffix.lower()
    now = datetime.now(timezone.utc).isoformat()

    src_local = raw_path.relative_to(PROJECT_ROOT).as_posix()
    src_meta = raw_path.with_suffix(".metadata.json").relative_to(PROJECT_ROOT).as_posix()

    try:
        if ext == ".pdf":
            text = parse_pdf(raw_path.read_bytes())
        else:
            text = parse_html(raw_path.read_bytes())
    except Exception as e:
        return {
            "id": meta.get("id", raw_path.stem),
            "source_id": meta.get("id", raw_path.stem),
            "title": meta.get("title"),
            "url": meta.get("url"),
            "doc_type": meta.get("doc_type"),
            "category": meta.get("category"),
            "year": meta.get("year"),
            "quarter": meta.get("quarter"),
            "text": "",
            "text_length": 0,
            "source_local_path": src_local,
            "source_metadata_path": src_meta,
            "parsed_at": now,
            "status": "failed",
            "error": str(e),
        }

    if not text:
        return {
            "id": meta.get("id", raw_path.stem),
            "source_id": meta.get("id", raw_path.stem),
            "title": meta.get("title"),
            "url": meta.get("url"),
            "doc_type": meta.get("doc_type"),
            "category": meta.get("category"),
            "year": meta.get("year"),
            "quarter": meta.get("quarter"),
            "text": "",
            "text_length": 0,
            "source_local_path": src_local,
            "source_metadata_path": src_meta,
            "parsed_at": now,
            "status": "empty_text",
            "error": "Empty text after extraction",
        }

    return {
        "id": meta.get("id", raw_path.stem),
        "source_id": meta.get("id", raw_path.stem),
        "title": meta.get("title"),
        "url": meta.get("url"),
        "doc_type": meta.get("doc_type"),
        "category": meta.get("category"),
        "year": meta.get("year"),
        "quarter": meta.get("quarter"),
        "text": text,
        "text_length": len(text),
        "source_local_path": src_local,
        "source_metadata_path": src_meta,
        "parsed_at": now,
        "status": "parsed",
        "error": None,
    }


def main() -> None:
    logger.info("Starting parse")

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_files = discover_raw_files()
    if not raw_files:
        logger.warning("No raw files found in %s", DATA_RAW_DIR)
        sys.exit(0)

    logger.info("Discovered %d raw file(s)", len(raw_files))

    documents = []
    report_entries = []
    parsed_count = 0
    failed_count = 0
    empty_count = 0
    skipped_count = 0

    for raw_path in raw_files:
        meta = load_metadata(raw_path)
        if meta is None:
            skipped_count += 1
            report_entries.append({
                "source": raw_path.name,
                "status": "skipped",
                "error": "Metadata not found or invalid",
            })
            continue

        if meta.get("status") == "failed":
            skipped_count += 1
            report_entries.append({
                "source": raw_path.name,
                "status": "skipped",
                "error": "Source download failed",
            })
            logger.info("Skipped  %s — source download failed", raw_path.name)
            continue

        doc = process_document(raw_path, meta)

        if doc["status"] == "parsed":
            documents.append(doc)
            parsed_count += 1
            logger.info("Parsed   %s — %d chars", doc["source_id"], doc["text_length"])
        elif doc["status"] == "empty_text":
            empty_count += 1
            report_entries.append({
                "source": raw_path.name,
                "status": "empty_text",
                "error": doc["error"],
            })
            logger.warning("Empty    %s — %s", doc["source_id"], doc["error"])
        else:
            failed_count += 1
            report_entries.append({
                "source": raw_path.name,
                "status": "failed",
                "error": doc["error"],
            })
            logger.error("Failed   %s — %s", doc["source_id"], doc["error"])

    docs_path = DATA_PROCESSED_DIR / "documents.jsonl"
    with docs_path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    total_discovered = len(raw_files)
    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "total_discovered": total_discovered,
        "parsed": parsed_count,
        "failed": failed_count,
        "empty_text": empty_count,
        "skipped": skipped_count,
        "results": report_entries,
    }

    report_path = DATA_PROCESSED_DIR / "parse_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "Done — parsed=%d, empty=%d, failed=%d, skipped=%d",
        parsed_count,
        empty_count,
        failed_count,
        skipped_count,
    )

    if parsed_count == 0:
        logger.error("No documents parsed successfully — exiting with code 1")
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
