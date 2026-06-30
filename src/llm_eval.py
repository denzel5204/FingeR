"""Optional automatic answer evaluation via LLM judge.
Append-only JSONL storage. Must not affect answer generation or retrieval.
"""
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT
from src.llm import generate_completion, resolve_llm_config, llm_transport_kwargs

LLM_EVAL_ROOT = PROJECT_ROOT / "data" / "llm_eval"

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = (
    "Ты — эксперт по оценке качества ответов финансового ассистента "
    "Банка России.\n"
    "Оценивай ответ ТОЛЬКО по предоставленным вопросу, ответу ассистента, "
    "контексту и источникам.\n"
    "Не отвечай на исходный вопрос. Не используй внешние знания.\n\n"
    "Критерии оценки:\n"
    "1. grounded (bool) — соответствует ли ответ фактам из контекста?\n"
    "   True если все утверждения подтверждаются, False если есть вымысел.\n"
    "2. completeness (1-5) — насколько полно ответ покрывает вопрос.\n"
    "   5 = исчерпывающе, 1 = очень поверхностно.\n"
    "3. usefulness (1-5) — насколько ответ практически полезен для аналитика.\n"
    "   5 = очень полезно.\n"
    "4. citation_quality (1-5) — насколько хорошо ответ использует "
    "и цитирует источники.\n"
    "   5 = отличное цитирование.\n"
    "5. hallucination_risk (1-5) — риск галлюцинации.\n"
    "   1 = минимальный, 5 = высокий (есть неподтверждённые утверждения).\n"
    "6. rationale (str) — краткое обоснование оценки на русском языке "
    "(2-3 предложения).\n\n"
    "Правила:\n"
    "- Если контекст пустой или отсутствует, grounded=false, "
    "hallucination_risk=5.\n"
    "- Если ответ содержит утверждения, отсутствующие в контексте, "
    "ставь grounded=false и повышай hallucination_risk.\n"
    "- Если контекста достаточно, а ответ полный, ставь высокие оценки.\n\n"
    "Верни ТОЛЬКО JSON без markdown-разметки и без пояснений.\n"
    'Формат: {"grounded": true, "completeness": 4, "usefulness": 3, '
    '"citation_quality": 4, "hallucination_risk": 1, "rationale": "..."}'
)


def _parse_eval_response(raw: str) -> dict:
    text = raw.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "grounded": None,
        "completeness": None,
        "usefulness": None,
        "citation_quality": None,
        "hallucination_risk": None,
        "rationale": "",
        "error": "Failed to parse JSON from judge response",
        "raw": raw,
    }


def _compute_record_score(evaluation: dict) -> float | None:
    sub_scores = []
    g = evaluation.get("grounded")
    if g is not None:
        sub_scores.append(1.0 if g else 0.0)
    c = evaluation.get("completeness")
    if c is not None:
        sub_scores.append(c / 5.0)
    u = evaluation.get("usefulness")
    if u is not None:
        sub_scores.append(u / 5.0)
    cq = evaluation.get("citation_quality")
    if cq is not None:
        sub_scores.append(cq / 5.0)
    hr = evaluation.get("hallucination_risk")
    if hr is not None:
        sub_scores.append(1.0 - ((hr - 1) / 4.0))
    if not sub_scores:
        return None
    return round(sum(sub_scores) / len(sub_scores), 4)


def _build_judge_user_prompt(
    question: str,
    answer: str,
    context: str | None = None,
    sources: list[dict] | None = None,
) -> str:
    parts = [f"### Вопрос\n{question}"]
    parts.append(f"### Ответ ассистента\n{answer}")
    parts.append(f"### Контекст (документы)\n{context or 'Контекст не предоставлен'}")
    if sources:
        src_lines = []
        for s in sources:
            title = s.get("title", "")
            url = s.get("url", "")
            if title and url:
                src_lines.append(f"- {title} — {url}")
            elif title:
                src_lines.append(f"- {title}")
        parts.append("### Источники\n" + "\n".join(src_lines) if src_lines else "### Источники\nНет информации")
    else:
        parts.append("### Источники\nНет информации об источниках")
    return "\n\n".join(parts)


def evaluate_answer(
    question: str,
    answer: str,
    context: str | None = None,
    sources: list[dict] | None = None,
    llm_policy: dict | None = None,
) -> dict:
    user_prompt = _build_judge_user_prompt(question, answer, context, sources)
    provider_cfg = resolve_llm_config(llm_policy)
    _eval_provider = provider_cfg.get("provider")
    _eval_model = provider_cfg.get("model")

    try:
        raw = generate_completion(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=1024,
            temperature=0.0,
            **llm_transport_kwargs(provider_cfg),
        )
    except Exception as e:
        return {
            "evaluation": {
                "provider": _eval_provider,
                "model": _eval_model,
                "grounded": None,
                "completeness": None,
                "usefulness": None,
                "citation_quality": None,
                "hallucination_risk": None,
                "score": None,
                "rationale": "",
                "raw": str(e),
                "error": f"LLM call failed: {e}",
            }
        }

    parsed = _parse_eval_response(raw)
    error = parsed.pop("error", None) if isinstance(parsed, dict) else "Unexpected parse result"
    raw_text = parsed.pop("raw", None) if isinstance(parsed, dict) else raw

    if error:
        return {
            "evaluation": {
                "provider": _eval_provider,
                "model": _eval_model,
                "grounded": None,
                "completeness": None,
                "usefulness": None,
                "citation_quality": None,
                "hallucination_risk": None,
                "score": None,
                "rationale": "",
                "raw": raw_text or raw,
                "error": error,
            }
        }

    score = _compute_record_score(parsed)
    return {
        "evaluation": {
            "provider": _eval_provider,
            "model": _eval_model,
            **parsed,
            "score": score,
            "raw": raw,
            "error": None,
        }
    }


def compute_llm_eval_score(record: dict) -> dict:
    evaluation = record.get("evaluation", {})
    if evaluation.get("error"):
        score = None
    else:
        score = evaluation.get("score")
        if score is None:
            score = _compute_record_score(evaluation)
    if score is not None:
        return {"score": score, "available": True, "details": evaluation}
    return {"score": None, "available": False, "details": evaluation}


def _ensure_dir(kb_id: str) -> Path:
    p = LLM_EVAL_ROOT
    p.mkdir(parents=True, exist_ok=True)
    return p


def _llm_eval_path(kb_id: str) -> Path:
    return LLM_EVAL_ROOT / f"{kb_id}.jsonl"


def save_llm_eval(kb_id: str, interaction_id: str, eval_result: dict) -> dict:
    _ensure_dir(kb_id)
    path = _llm_eval_path(kb_id)

    record = {
        "id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "interaction_id": interaction_id,
        "kb_id": kb_id,
        "evaluation": eval_result.get("evaluation", eval_result),
    }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Saved LLM eval for interaction %s in KB %s", interaction_id, kb_id)
    return record


def load_llm_evals(kb_id: str | None = None, limit: int | None = 50) -> list[dict]:
    if not LLM_EVAL_ROOT.exists():
        return []

    if kb_id:
        paths = [_llm_eval_path(kb_id)]
    else:
        paths = sorted(LLM_EVAL_ROOT.glob("*.jsonl"))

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


def get_llm_eval_for_interaction(
    interaction_id: str, kb_id: str | None = None
) -> dict | None:
    if not LLM_EVAL_ROOT.exists():
        return None

    if kb_id:
        paths = [_llm_eval_path(kb_id)]
    else:
        paths = sorted(LLM_EVAL_ROOT.glob("*.jsonl"))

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
                    if record.get("interaction_id") == interaction_id:
                        return record
                except (json.JSONDecodeError, KeyError):
                    continue

    return None


def summarize_llm_eval(kb_id: str | None = None) -> dict:
    records = load_llm_evals(kb_id=kb_id, limit=None)
    if not records:
        return {
            "total": 0,
            "available": False,
            "avg_score": None,
            "avg_completeness": None,
            "avg_usefulness": None,
            "avg_citation_quality": None,
            "avg_hallucination_risk": None,
            "grounded_pct": None,
            "recent": [],
        }

    total = len(records)
    scores = []
    comp_vals = []
    use_vals = []
    cq_vals = []
    hr_vals = []
    grounded_true = 0
    grounded_total = 0

    for r in records:
        ev = r.get("evaluation", {})
        if ev.get("error"):
            continue
        s = ev.get("score")
        if s is not None:
            scores.append(s)
        else:
            s = _compute_record_score(ev)
            if s is not None:
                scores.append(s)

        g = ev.get("grounded")
        if g is not None:
            grounded_total += 1
            if g:
                grounded_true += 1
        c = ev.get("completeness")
        if c is not None:
            comp_vals.append(c)
        u = ev.get("usefulness")
        if u is not None:
            use_vals.append(u)
        cq = ev.get("citation_quality")
        if cq is not None:
            cq_vals.append(cq)
        hr = ev.get("hallucination_risk")
        if hr is not None:
            hr_vals.append(hr)

    avg_score = round(sum(scores) / len(scores), 4) if scores else None
    recent = records[:5]

    return {
        "total": total,
        "available": avg_score is not None,
        "avg_score": avg_score,
        "avg_completeness": round(sum(comp_vals) / len(comp_vals), 2) if comp_vals else None,
        "avg_usefulness": round(sum(use_vals) / len(use_vals), 2) if use_vals else None,
        "avg_citation_quality": round(sum(cq_vals) / len(cq_vals), 2) if cq_vals else None,
        "avg_hallucination_risk": round(sum(hr_vals) / len(hr_vals), 2) if hr_vals else None,
        "grounded_pct": round(grounded_true / grounded_total, 4) if grounded_total > 0 else None,
        "recent": recent,
    }
