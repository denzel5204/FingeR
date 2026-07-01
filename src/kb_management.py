import hashlib
import json
import logging
import re
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import kb_raw_dir, kb_processed_dir, kb_reports_dir, kb_vectorstore_dir
from src.knowledge_base import KB_CONFIG_DIR, normalize_knowledge_base_config

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = frozenset({
    ".txt", ".md", ".pdf", ".docx", ".csv", ".xlsx",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp",
})

_USER_AGENT = (
    "FinRegCopilot/1.0 (Research project; "
    "+https://github.com/finreg-copilot/finreg-copilot)"
)

MAX_DOWNLOAD_SIZE = 50 * 1024 * 1024
DOWNLOAD_TIMEOUT = 20

CONTENT_TYPE_EXTENSIONS = {
    "text/html": ".html",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/csv": ".csv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/tiff": ".tiff",
    "image/bmp": ".bmp",
}
_CONTENT_TYPE_EXTENSIONS_LOWER = {k.lower(): v for k, v in CONTENT_TYPE_EXTENSIONS.items()}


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
        raw_count = sum(
            1 for p in raw_dir.rglob("*")
            if p.is_file() and not (p.suffix == ".json" and p.stem.endswith(".metadata"))
        )

    has_chunks = (processed_dir / "chunks.jsonl").exists()

    has_vectorstore = (vectorstore_dir / "chroma.sqlite3").exists()

    has_reports = False
    if reports_dir.exists():
        has_reports = any(reports_dir.iterdir())

    return {
        "raw_count": raw_count,
        "has_chunks": has_chunks,
        "has_vectorstore": has_vectorstore,
        "has_reports": has_reports,
    }


def _detect_extension(url: str, content_type: str | None = None) -> str:
    if content_type:
        key = content_type.lower().split(";")[0].strip()
        ext = _CONTENT_TYPE_EXTENSIONS_LOWER.get(key)
        if ext:
            return ext

    path = urllib.parse.urlparse(url).path
    candidate = Path(path).suffix.lower()
    if candidate:
        return candidate

    return ".html"


def _safe_url_filename(url: str, content_type: str | None = None) -> str:
    path = urllib.parse.urlparse(url).path
    basename = Path(path).name
    if basename and "." in basename and len(basename) < 120:
        return basename

    ext = _detect_extension(url, content_type)
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"{h}{ext}"


def _unique_path(raw_dir: Path, filename: str) -> Path:
    path = raw_dir / filename
    if not path.exists():
        return path
    stem = path.stem
    ext = path.suffix
    counter = 2
    while True:
        candidate = raw_dir / f"{stem}_{counter}{ext}"
        if not candidate.exists():
            return candidate
        counter += 1


def _save_url_metadata(raw_dir: Path, filename: str, url: str, content_type: str) -> None:
    meta = {
        "source_url": url,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "content_type": content_type,
        "downloaded_from_url": True,
    }
    meta_path = raw_dir / f"{filename}.metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def download_url(kb_id: str, url: str) -> dict:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return {"status": "error", "name": None, "content_type": None, "size_bytes": 0, "error": "Неподдерживаемый протокол. Допускается только http:// и https://."}

    raw_dir = kb_raw_dir(kb_id)
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        content_type = None
        try:
            head = requests.head(url, timeout=DOWNLOAD_TIMEOUT, headers={"User-Agent": _USER_AGENT}, allow_redirects=True)
            content_type = head.headers.get("Content-Type", "").split(";")[0].strip() or None
        except requests.RequestException:
            pass

        filename = _safe_url_filename(url, content_type)
        unique_name = _unique_path(raw_dir, filename).name

        response = requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT, headers={"User-Agent": _USER_AGENT}, allow_redirects=True)
        response.raise_for_status()

        final_type = response.headers.get("Content-Type", "").split(";")[0].strip()
        if final_type and not content_type:
            content_type = final_type

        total = 0
        chunks = []
        for chunk in response.iter_content(chunk_size=8192):
            total += len(chunk)
            if total > MAX_DOWNLOAD_SIZE:
                return {"status": "error", "name": unique_name, "content_type": content_type, "size_bytes": total, "error": "Превышен максимальный размер файла (50 МБ)."}
            chunks.append(chunk)

        content = b"".join(chunks)
        (raw_dir / unique_name).write_bytes(content)

        _save_url_metadata(raw_dir, unique_name, url, content_type or final_type or "application/octet-stream")

        logger.info("Downloaded %s -> %s (%d bytes, %s)", url, unique_name, total, content_type)
        return {"status": "saved", "name": unique_name, "content_type": content_type or "application/octet-stream", "size_bytes": total, "error": None}

    except requests.Timeout:
        return {"status": "error", "name": None, "content_type": None, "size_bytes": 0, "error": "Превышено время ожидания ответа сервера."}
    except requests.ConnectionError:
        return {"status": "error", "name": None, "content_type": None, "size_bytes": 0, "error": "Не удалось подключиться к серверу."}
    except requests.RequestException as e:
        return {"status": "error", "name": None, "content_type": None, "size_bytes": 0, "error": f"Ошибка загрузки: {e}"}
    except Exception as e:
        logger.exception("Unexpected error downloading %s", url)
        return {"status": "error", "name": None, "content_type": None, "size_bytes": 0, "error": f"Неожиданная ошибка: {e}"}
