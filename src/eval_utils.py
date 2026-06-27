"""Load evaluation results from evals/ directory."""
import json
from pathlib import Path

from src.config import PROJECT_ROOT

EVAL_FILES = {
    "Dense": "retrieval_eval_results.json",
    "BM25": "bm25_eval_results.json",
    "Hybrid": "hybrid_eval_results.json",
    "Reranked": "rerank_eval_results.json",
}

ANSWER_EVAL_FILE = "answer_eval_results.json"


def load_eval_results(eval_dir: Path | None = None) -> dict[str, dict | None]:
    """Return dict mapping method name -> parsed JSON or None if missing."""
    if eval_dir is None:
        eval_dir = PROJECT_ROOT / "evals"
    results: dict[str, dict | None] = {}
    for name, filename in EVAL_FILES.items():
        path = eval_dir / filename
        if path.exists():
            results[name] = json.loads(path.read_text(encoding="utf-8"))
        else:
            results[name] = None
    return results


def load_answer_eval_results(eval_dir: Path | None = None) -> dict | None:
    """Return parsed answer evaluation JSON or None if file is missing."""
    if eval_dir is None:
        eval_dir = PROJECT_ROOT / "evals"
    path = eval_dir / ANSWER_EVAL_FILE
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None
