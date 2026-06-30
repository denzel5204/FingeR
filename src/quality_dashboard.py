"""Quality dashboard — read-only aggregation of evaluation and user feedback."""
import json
import logging

from src.config import kb_reports_dir
from src.feedback import summarize_feedback
from src.llm_eval import summarize_llm_eval

logger = logging.getLogger(__name__)

BASE_WEIGHTS = {
    "expert": 0.5,
    "llm_eval": 0.3,
    "user": 0.2,
}


def load_answer_eval_report(kb_id: str) -> dict | None:
    path = kb_reports_dir(kb_id) / "answer_eval_results.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from pathlib import Path
    from src.config import PROJECT_ROOT
    fallback = PROJECT_ROOT / "evals" / "answer_eval_results.json"
    if fallback.exists():
        return json.loads(fallback.read_text(encoding="utf-8"))
    return None


def summarize_answer_eval(report: dict) -> dict:
    queries = report.get("queries", [])
    annotated = sum(
        1 for q in queries
        if q.get("annotation", {}).get("grounded") is not None
        or q.get("annotation", {}).get("completeness") is not None
        or q.get("annotation", {}).get("usefulness") is not None
    )
    grounded_true = sum(1 for q in queries if q.get("annotation", {}).get("grounded") is True)
    grounded_total = sum(1 for q in queries if q.get("annotation", {}).get("grounded") is not None)
    grounded_pct = (grounded_true / grounded_total) if grounded_total > 0 else None

    comp_vals = [
        q["annotation"]["completeness"]
        for q in queries if q.get("annotation", {}).get("completeness") is not None
    ]
    avg_completeness = (sum(comp_vals) / len(comp_vals)) if comp_vals else None

    use_vals = [
        q["annotation"]["usefulness"]
        for q in queries if q.get("annotation", {}).get("usefulness") is not None
    ]
    avg_usefulness = (sum(use_vals) / len(use_vals)) if use_vals else None

    summary = report.get("summary", {})
    return {
        "total": summary.get("total", 0),
        "completed": summary.get("completed", 0),
        "errors": summary.get("errors", 0),
        "annotated": annotated,
        "grounded_pct": grounded_pct,
        "avg_completeness": avg_completeness,
        "avg_usefulness": avg_usefulness,
    }


def compute_user_score(kb_id: str) -> dict:
    stats = summarize_feedback(kb_id)
    if stats["total"] == 0:
        return {"score": None, "available": False}
    return {"score": stats["positive_ratio"], "available": True}


def compute_llm_eval_component(kb_id: str) -> dict:
    stats = summarize_llm_eval(kb_id)
    if stats.get("available") and stats.get("avg_score") is not None:
        return {"score": stats["avg_score"], "available": True, "details": stats}
    return {"score": None, "available": False}


def compute_expert_score(report: dict) -> dict:
    if not report:
        return {"score": None, "available": False, "annotated_queries": 0}
    queries = report.get("queries", [])
    query_scores = []
    for q in queries:
        ann = q.get("annotation", {})
        g = ann.get("grounded")
        c = ann.get("completeness")
        u = ann.get("usefulness")
        if g is None and c is None and u is None:
            continue
        sub_scores = []
        if g is not None:
            sub_scores.append(1.0 if g else 0.0)
        if c is not None:
            sub_scores.append(c / 5.0)
        if u is not None:
            sub_scores.append(u / 5.0)
        if sub_scores:
            query_scores.append(sum(sub_scores) / len(sub_scores))
    if not query_scores:
        return {"score": None, "available": False, "annotated_queries": 0}
    return {
        "score": sum(query_scores) / len(query_scores),
        "available": True,
        "annotated_queries": len(query_scores),
    }


def compute_composite_score(
    expert: dict,
    llm_eval: dict,
    user: dict,
) -> dict:
    components = {
        "expert": expert,
        "llm_eval": llm_eval,
        "user": user,
    }
    filled_weight = 0.0
    weighted_sum = 0.0
    for key, weight in BASE_WEIGHTS.items():
        comp = components[key]
        if comp.get("available") and comp.get("score") is not None:
            weighted_sum += comp["score"] * weight
            filled_weight += weight
    if filled_weight == 0:
        return {
            "score": None,
            "available": False,
            "filled_weight": 0.0,
            "components": components,
            "weights": dict(BASE_WEIGHTS),
        }
    return {
        "score": weighted_sum / filled_weight,
        "available": True,
        "filled_weight": filled_weight,
        "components": components,
        "weights": dict(BASE_WEIGHTS),
    }
