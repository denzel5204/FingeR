import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import DATA_RAW_DIR, PROJECT_ROOT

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

SOURCES = [
    {
        "id": "cbr_stat_protection",
        "title": "Bank of Russia consumer protection statistics",
        "url": "https://www.cbr.ru/statistics/protection/",
        "doc_type": "html",
        "category": "complaints",
        "year": None,
        "quarter": None,
    },
    {
        "id": "cbr_event_28531",
        "title": "Bank of Russia Q1 2026 complaints news",
        "url": "https://www.cbr.ru/press/event/?id=28531",
        "doc_type": "html",
        "category": "complaints",
        "year": 2026,
        "quarter": 1,
    },
    {
        "id": "cbr_event_28287",
        "title": "Bank of Russia 2025 complaints news",
        "url": "https://www.cbr.ru/press/event/?id=28287",
        "doc_type": "html",
        "category": "complaints",
        "year": 2025,
        "quarter": None,
    },
    {
        "id": "cbr_behavioral_surveillance",
        "title": "Bank of Russia behavioral surveillance page",
        "url": "https://www.cbr.ru/protection_rights/behavioral_surveillance/",
        "doc_type": "html",
        "category": "behavioral_surveillance",
        "year": None,
        "quarter": None,
    },
    {
        "id": "cbr_ai_finmarket",
        "title": "Bank of Russia AI on financial market page",
        "url": "https://www.cbr.ru/fintech/primenenie-iskusstvennogo-intellekta-na-finansovom-rynke/",
        "doc_type": "html",
        "category": "ai_finmarket",
        "year": None,
        "quarter": None,
    },
]


def ensure_dirs() -> None:
    categories = {s["category"] for s in SOURCES}
    for cat in categories:
        (DATA_RAW_DIR / cat).mkdir(parents=True, exist_ok=True)


def source_path(source: dict) -> Path:
    return DATA_RAW_DIR / source["category"] / f'{source["id"]}.{source["doc_type"]}'


def metadata_path(source: dict) -> Path:
    return DATA_RAW_DIR / source["category"] / f'{source["id"]}.metadata.json'


def download_source(source: dict) -> tuple[str, str | None]:
    path = source_path(source)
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


def save_metadata(source: dict, status: str, error: str | None = None) -> None:
    mpath = metadata_path(source)
    local = source_path(source)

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
    logger.info("Starting ingestion for %d sources", len(SOURCES))
    ensure_dirs()

    results = []
    for source in SOURCES:
        status, error = download_source(source)
        save_metadata(source, status, error)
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

    if failed == len(SOURCES):
        logger.error("All sources failed — exiting with code 1")
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
