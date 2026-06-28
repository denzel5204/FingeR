import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import PROJECT_ROOT, kb_raw_dir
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest sources for a knowledge base"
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
    sources = kb["sources"]
    raw_dir = kb_raw_dir(kb["id"])
    logger.info(
        "Starting ingestion for %d sources (KB: %s) -> %s",
        len(sources),
        kb["id"],
        raw_dir,
    )
    ensure_dirs(sources, raw_dir)

    results = []
    for source in sources:
        status, error = download_source(source, raw_dir)
        save_metadata(source, status, raw_dir, error)
        results.append(status)

    downloaded = results.count("downloaded")
    skipped = results.count("skipped")
    failed = results.count("failed")

    logger.info(
        "Done — downloaded=%d, skipped=%d, failed=%d",
        downloaded,
        skipped,
        failed,
    )

    if failed == len(sources):
        logger.error("All sources failed — exiting with code 1")
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
