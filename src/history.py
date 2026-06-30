import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT

HISTORY_ROOT = PROJECT_ROOT / "data" / "history"

logger = logging.getLogger(__name__)


def _ensure_history_dir(kb_id: str) -> Path:
    path = HISTORY_ROOT
    path.mkdir(parents=True, exist_ok=True)
    return path


def _history_path(kb_id: str) -> Path:
    return HISTORY_ROOT / f"{kb_id}.jsonl"


def _compact_sources(sources: list[dict], max_sources: int = 10) -> list[dict]:
    compact = []
    for s in sources[:max_sources]:
        compact.append({
            "rank": s.get("rank"),
            "title": s.get("title", ""),
            "url": s.get("url", ""),
            "chunk_id": s.get("chunk_id", ""),
        })
    return compact


def save_interaction(
    kb_id: str,
    question: str,
    answer: str,
    sources: list[dict],
    metadata: dict | None = None,
) -> str:
    _ensure_history_dir(kb_id)
    path = _history_path(kb_id)

    interaction_id = uuid.uuid4().hex
    record = {
        "id": interaction_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kb_id": kb_id,
        "question": question,
        "answer": answer,
        "sources": _compact_sources(sources),
        "metadata": metadata or {},
    }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Saved interaction %s for KB %s", interaction_id, kb_id)
    return interaction_id


def load_history(kb_id: str | None = None, limit: int | None = 50) -> list[dict]:
    if not HISTORY_ROOT.exists():
        return []

    if kb_id:
        paths = [_history_path(kb_id)]
    else:
        paths = sorted(HISTORY_ROOT.glob("*.jsonl"))

    records: list[dict] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except (json.JSONDecodeError, KeyError):
                    logger.warning("Skipping corrupted line in %s", path)

    records.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    if limit is not None:
        return records[:limit]
    return records


def get_interaction(interaction_id: str, kb_id: str | None = None) -> dict | None:
    if not HISTORY_ROOT.exists():
        return None

    if kb_id:
        paths = [_history_path(kb_id)]
    else:
        paths = sorted(HISTORY_ROOT.glob("*.jsonl"))

    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if record.get("id") == interaction_id:
                        return record
                except (json.JSONDecodeError, KeyError):
                    continue

    return None
