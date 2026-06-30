"""Read-only cross-KB leaderboard aggregating quality metrics."""

import logging

from src.feedback import load_feedback
from src.history import load_history
from src.knowledge_base import available_knowledge_bases, load_knowledge_base
from src.llm_eval import load_llm_evals
from src.quality_dashboard import (
    compute_composite_score,
    compute_expert_score,
    compute_llm_eval_component,
    compute_user_score,
    load_answer_eval_report,
)

logger = logging.getLogger(__name__)


def compute_leaderboard() -> list[dict]:
    rows = []
    for path in available_knowledge_bases():
        kb = load_knowledge_base(path)
        kb_id = kb["id"]
        kb_name = kb.get("name", kb_id)

        report = load_answer_eval_report(kb_id)
        expert = compute_expert_score(report)
        llm_eval = compute_llm_eval_component(kb_id)
        user = compute_user_score(kb_id)
        composite = compute_composite_score(expert, llm_eval, user)

        history_count = len(load_history(kb_id, limit=None))
        feedback_count = len(load_feedback(kb_id))
        llm_eval_count = len(load_llm_evals(kb_id, limit=None))

        rows.append({
            "kb_id": kb_id,
            "kb_name": kb_name,
            "composite": composite,
            "expert": expert,
            "llm_eval": llm_eval,
            "user": user,
            "history_count": history_count,
            "feedback_count": feedback_count,
            "llm_eval_count": llm_eval_count,
        })

    rows.sort(key=lambda r: (
        0 if r["composite"]["available"] else 1,
        -(r["composite"]["score"] or 0) if r["composite"]["available"] else 0,
        -(r["composite"]["filled_weight"]) if r["composite"]["available"] else 0,
        -(r["history_count"]),
        r["kb_name"],
    ))

    return rows
