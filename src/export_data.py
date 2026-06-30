"""Export quality and evaluation data to CSV, JSON, and XLSX.
Read-only — generates bytes on demand, no writes to disk.
"""
import json
from io import BytesIO

import pandas as pd

from src.feedback import load_feedback
from src.history import load_history
from src.leaderboard import compute_leaderboard
from src.llm_eval import load_llm_evals


def _serialize(data: list[dict], fmt: str) -> str | bytes:
    if fmt == "json":
        return json.dumps(data, ensure_ascii=False, indent=2, default=str)
    df = pd.DataFrame(data)
    if fmt == "csv":
        return df.to_csv(index=False, encoding="utf-8-sig")
    if fmt == "xlsx":
        buf = BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False)
        return buf.getvalue()
    raise ValueError(f"Unsupported format: {fmt!r}")


def _flatten_leaderboard_row(r: dict) -> dict:
    return {
        "kb_id": r["kb_id"],
        "kb_name": r["kb_name"],
        "composite_score": r["composite"].get("score"),
        "composite_available": r["composite"].get("available", False),
        "composite_coverage": r["composite"].get("filled_weight"),
        "expert_score": r["expert"].get("score"),
        "expert_available": r["expert"].get("available", False),
        "llm_eval_score": r["llm_eval"].get("score"),
        "llm_eval_available": r["llm_eval"].get("available", False),
        "user_score": r["user"].get("score"),
        "user_available": r["user"].get("available", False),
        "history_count": r["history_count"],
        "feedback_count": r["feedback_count"],
        "llm_eval_count": r["llm_eval_count"],
    }


def _flatten_llm_eval_row(r: dict) -> dict:
    ev = r.get("evaluation", {})
    return {
        "id": r.get("id"),
        "created_at": r.get("created_at"),
        "interaction_id": r.get("interaction_id"),
        "kb_id": r.get("kb_id"),
        "grounded": ev.get("grounded"),
        "completeness": ev.get("completeness"),
        "usefulness": ev.get("usefulness"),
        "citation_quality": ev.get("citation_quality"),
        "hallucination_risk": ev.get("hallucination_risk"),
        "score": ev.get("score"),
        "rationale": ev.get("rationale"),
        "error": ev.get("error"),
    }


def export_leaderboard(fmt: str = "csv") -> str | bytes:
    lb = compute_leaderboard()
    rows = [_flatten_leaderboard_row(r) for r in lb]
    return _serialize(rows, fmt)


def export_history(kb_id: str, fmt: str = "csv") -> str | bytes:
    rows = load_history(kb_id, limit=None)
    return _serialize(rows, fmt)


def export_feedback(kb_id: str, fmt: str = "csv") -> str | bytes:
    rows = load_feedback(kb_id)
    return _serialize(rows, fmt)


def export_llm_evals(kb_id: str, fmt: str = "csv") -> str | bytes:
    rows = load_llm_evals(kb_id, limit=None)
    flat = [_flatten_llm_eval_row(r) for r in rows]
    return _serialize(flat, fmt)
