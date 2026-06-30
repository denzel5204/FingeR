import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT
from src.history import get_interaction

FEEDBACK_ROOT = PROJECT_ROOT / "data" / "feedback"

logger = logging.getLogger(__name__)

_RATING_VALID = {1, -1}


def _ensure_feedback_dir(kb_id: str) -> Path:
    path = FEEDBACK_ROOT
    path.mkdir(parents=True, exist_ok=True)
    return path


def _feedback_path(kb_id: str) -> Path:
    return FEEDBACK_ROOT / f"{kb_id}.jsonl"


def save_feedback(
    interaction_id: str,
    rating: int,
    comment: str = "",
    kb_id: str | None = None,
) -> dict:
    if rating not in _RATING_VALID:
        raise ValueError(f"rating must be 1 or -1, got {rating!r}")

    if kb_id is None:
        interaction = get_interaction(interaction_id)
        kb_id = interaction["kb_id"] if interaction else "_unknown"

    _ensure_feedback_dir(kb_id)
    path = _feedback_path(kb_id)

    record = {
        "id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "interaction_id": interaction_id,
        "kb_id": kb_id,
        "rating": rating,
        "comment": comment,
    }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Saved feedback for interaction %s in KB %s (rating=%d)", interaction_id, kb_id, rating)
    return record


def load_feedback(kb_id: str | None = None) -> list[dict]:
    if not FEEDBACK_ROOT.exists():
        return []

    if kb_id:
        paths = [_feedback_path(kb_id)]
    else:
        paths = sorted(FEEDBACK_ROOT.glob("*.jsonl"))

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

    return records


def get_feedback_for_interaction(interaction_id: str) -> list[dict]:
    if not FEEDBACK_ROOT.exists():
        return []

    records: list[dict] = []
    for path in sorted(FEEDBACK_ROOT.glob("*.jsonl")):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if record.get("interaction_id") == interaction_id:
                        records.append(record)
                except (json.JSONDecodeError, KeyError):
                    continue

    return records


def summarize_feedback(kb_id: str | None = None) -> dict:
    records = load_feedback(kb_id=kb_id)

    total = len(records)
    positive = sum(1 for r in records if r.get("rating") == 1)
    negative = sum(1 for r in records if r.get("rating") == -1)
    positive_ratio = round(positive / total, 4) if total > 0 else None

    comments = [
        {"created_at": r.get("created_at", ""), "comment": r.get("comment", "")}
        for r in records
        if r.get("comment")
    ]
    comments.sort(key=lambda c: c["created_at"], reverse=True)
    recent_comments = comments[:5]

    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "positive_ratio": positive_ratio,
        "recent_comments": recent_comments,
    }
