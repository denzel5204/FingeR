import json
import logging
import re
from pathlib import Path

from src.config import kb_raw_dir, kb_processed_dir, kb_reports_dir, kb_vectorstore_dir
from src.knowledge_base import KB_CONFIG_DIR, normalize_knowledge_base_config

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = frozenset({
    ".txt", ".md", ".pdf", ".docx", ".csv", ".xlsx",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp",
})


def sanitize_kb_id(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"[^a-z0-9_-]", "", s)
    s = s.strip("_-")
    return s


def create_knowledge_base(
    kb_id: str,
    name: str,
    description: str,
    visibility: str,
    allow_cloud: bool,
    allow_local: bool,
) -> dict:
    sanitized = sanitize_kb_id(kb_id)
    if not sanitized:
        raise ValueError("kb_id is empty after sanitization")
    if not name.strip():
        raise ValueError("name is required")

    config_path = KB_CONFIG_DIR / f"{sanitized}.json"
    if config_path.exists():
        raise FileExistsError(f"Knowledge base '{sanitized}' already exists")

    raw_config = {
        "schema_version": 1,
        "id": sanitized,
        "name": name.strip(),
        "description": description.strip(),
        "visibility": visibility,
        "llm_policy": {
            "allow_cloud": allow_cloud,
            "allow_local": allow_local,
        },
    }

    config = normalize_knowledge_base_config(raw_config)

    KB_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Created KB config: %s", config_path)
    return config


def ensure_knowledge_base_dirs(kb_id: str) -> None:
    for path_fn in (kb_raw_dir, kb_processed_dir, kb_reports_dir, kb_vectorstore_dir):
        path_fn(kb_id).mkdir(parents=True, exist_ok=True)


def save_uploaded_files(kb_id: str, uploaded_files: list) -> list[dict]:
    raw_dir = kb_raw_dir(kb_id)
    raw_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for f in uploaded_files:
        safe_name = Path(f.name).name
        ext = Path(safe_name).suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            results.append({"name": safe_name, "status": "skipped", "reason": "unsupported extension"})
            continue

        try:
            content = f.read()
            (raw_dir / safe_name).write_bytes(content)
            results.append({"name": safe_name, "status": "saved", "reason": None})
        except Exception as e:
            results.append({"name": safe_name, "status": "error", "reason": str(e)})

    return results


def get_knowledge_base_status(kb_id: str) -> dict:
    raw_dir = kb_raw_dir(kb_id)
    processed_dir = kb_processed_dir(kb_id)
    reports_dir = kb_reports_dir(kb_id)
    vectorstore_dir = kb_vectorstore_dir(kb_id)

    raw_count = 0
    if raw_dir.exists():
        raw_count = sum(1 for _ in raw_dir.iterdir() if _.is_file())

    has_chunks = (processed_dir / "chunks.jsonl").exists()

    has_vectorstore = False
    if vectorstore_dir.exists():
        has_vectorstore = any(vectorstore_dir.iterdir())

    has_reports = False
    if reports_dir.exists():
        has_reports = any(reports_dir.iterdir())

    return {
        "raw_count": raw_count,
        "has_chunks": has_chunks,
        "has_vectorstore": has_vectorstore,
        "has_reports": has_reports,
    }
