import argparse
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

from src.config import PROJECT_ROOT, kb_raw_dir, kb_processed_dir, kb_reports_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

SKIP_FILES = {".gitkeep", "Thumbs.db", ".DS_Store"}


def discover_raw_files(raw_dir: Path) -> list[Path]:
    files = []
    for path in sorted(raw_dir.rglob("*")):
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


BOILERPLATE_LINES = {
    "Что вы хотите найти?",
    "Искать",
    "Деятельность",
    "Финансовые рынки",
    "Документы и данные",
    "О Банке России",
    "Сервисы",
    "Меры защиты финансового рынка",
    "Страница была полезной?",
    "Да",
    "Нет",
    "Подтвердить",
    "Версия для слабовидящих",
    "Карта сайта",
    "Обратная связь",
    "Сообщить о неточности",
    "Обычная версия",
    "Все сервисы",
    "Показать",
    "Скрыть",
    "www.cbr.ru",
    "Новости",
    "Решения Банка России",
    "Контактная информация",
    "О сайте",
    "Обратиться в Банк России",
    "RU",
    "EN",
    "Осторожно: мошенники!",
}

BOILERPLATE_PREFIXES = [
    "На сайте Банка России используются",
    "Оставаясь на www.cbr.ru",
    "107016",
    "Последнее обновление страницы:",
]

FOOTER_MARKERS = [
    "Страница была полезной?",
    "Последнее обновление страницы:",
    "Наверх",
    "На сайте Банка России используются файлы cookie",
    "Оставаясь на www.cbr.ru",
    "© Банк России",
]

PHONE_RE = re.compile(r"^(\+?7|8)[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}")


def trim_to_main_content(lines: list[str], h1_text: str | None) -> list[str]:
    if not h1_text:
        return lines
    h1_lower = h1_text.strip().lower()
    for i, line in enumerate(lines):
        if h1_lower in line.lower().strip():
            return lines[i:]
    return lines


def trim_after_footer_marker(lines: list[str]) -> list[str]:
    result = []
    for line in lines:
        s = line.strip()
        if any(s.startswith(m) or s == m for m in FOOTER_MARKERS):
            break
        result.append(line)
    return result


def remove_boilerplate_lines(text: str) -> str:
    lines = text.split("\n")
    filtered = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s in BOILERPLATE_LINES:
            continue
        if any(s.startswith(p) for p in BOILERPLATE_PREFIXES):
            continue
        if PHONE_RE.fullmatch(s):
            continue
        filtered.append(line)
    return "\n".join(filtered)


def parse_html(content: bytes) -> str:
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form", "button", "svg"]):
        tag.decompose()

    h1_tag = soup.find("h1")
    h1_text = h1_tag.get_text(strip=True) if h1_tag else None

    container = soup.find("main") or soup.find("article")

    if container:
        text = container.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)

    lines = text.split("\n")
    lines = trim_to_main_content(lines, h1_text)
    lines = trim_after_footer_marker(lines)
    text = "\n".join(lines)

    text = remove_boilerplate_lines(text)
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
    parser = argparse.ArgumentParser(
        description="Parse raw documents into processed documents"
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
    raw_dir = kb_raw_dir(kb_id)
    processed_dir = kb_processed_dir(kb_id)
    reports_dir = kb_reports_dir(kb_id)

    logger.info("Starting parse for KB: %s", kb_id)
    logger.info("Raw dir: %s", raw_dir)
    logger.info("Processed dir: %s", processed_dir)

    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_files = discover_raw_files(raw_dir)
    if not raw_files:
        logger.warning("No raw files found in %s", raw_dir)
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

    docs_path = processed_dir / "documents.jsonl"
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

    report_path = reports_dir / "parse_report.json"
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
