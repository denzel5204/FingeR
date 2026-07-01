import json
import logging
import re
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import streamlit as st
import pandas as pd

from src.bm25_retrieve import load_chunks
from src.config import (
    SLOW_REQUEST_THRESHOLDS,
    kb_data_dir,
    kb_processed_dir,
    kb_raw_dir,
    kb_reports_dir,
    kb_vectorstore_dir,
)
from src.eval_utils import load_eval_results, load_answer_eval_results
from src.feedback import (
    get_feedback_for_interaction,
    load_feedback,
    save_feedback,
    summarize_feedback,
)
from src.quality_dashboard import (
    compute_composite_score,
    compute_expert_score,
    compute_llm_eval_component,
    compute_user_score as qd_compute_user_score,
    load_answer_eval_report,
)
from src.llm_eval import (
    evaluate_answer,
    get_llm_eval_for_interaction,
    save_llm_eval,
)
from src.history import load_history, save_interaction
from src.knowledge_base import available_knowledge_bases, load_knowledge_base
from src.analysis_profiles import get_profile, list_profiles, normalize_profile_id
from src.indexing_workflow import load_ingest_report, run_pipeline
from src.kb_management import (
    create_knowledge_base,
    delete_knowledge_base,
    delete_source,
    download_url,
    ensure_knowledge_base_dirs,
    get_knowledge_base_status,
    list_sources,
    sanitize_kb_id,
    save_uploaded_files,
)
from src.llm import PolicyBlockedError, get_provider_label, try_resolve_llm_config
from src.rag_answer import answer_question, retrieve_context
from src.roles import is_admin
st.set_page_config(page_title="FingeR", layout="wide")
st.title("FingeR")

logger = logging.getLogger(__name__)


def _user_friendly_error(e: Exception) -> str:
    msg = str(e)
    logger.exception("LLM request failed")
    if any(p in msg for p in ["429", "Too Many Requests"]):
        return (
            "Сервис языковой модели временно ограничил количество запросов.\n\n"
            "Попробуйте повторить запрос через 1–2 минуты "
            "или выберите другую разрешённую модель."
        )
    if any(p in msg for p in ["timeout", "timed out"]):
        return (
            "Не удалось получить ответ вовремя.\n\n"
            "Попробуйте повторить запрос или уменьшить глубину анализа."
        )
    if any(p in msg for p in ["ConnectionError", "Connection refused"]):
        return (
            "Не удалось подключиться к языковой модели.\n\n"
            "Проверьте подключение и попробуйте снова."
        )
    if any(p in msg for p in ["API key", "401", "403", "API_KEY"]):
        return (
            "Ошибка настройки языковой модели.\n\n"
            "Обратитесь к администратору."
        )
    if "No LLM provider available" in msg:
        return (
            "Для этой базы знаний не настроен доступный провайдер "
            "языковой модели.\n\n"
            "Проверьте политику базы знаний."
        )
    return (
        "Во время обработки запроса произошла ошибка.\n\n"
        "Попробуйте отправить запрос ещё раз."
    )


if "current_interaction_id" not in st.session_state:
    st.session_state["current_interaction_id"] = None

if "last_question" not in st.session_state:
    st.session_state["last_question"] = None
if "last_answer" not in st.session_state:
    st.session_state["last_answer"] = None
if "last_context" not in st.session_state:
    st.session_state["last_context"] = None
if "last_sources" not in st.session_state:
    st.session_state["last_sources"] = None

if "kb_created_name" not in st.session_state:
    st.session_state["kb_created_name"] = None

kb_paths = available_knowledge_bases()
kb_configs = [load_knowledge_base(path) for path in kb_paths]

if not kb_configs:
    st.sidebar.error("Конфигурации баз знаний не найдены.")
    st.stop()

# Pending KB selection (set by create/delete handlers, consumed before widget)
pending_id = st.session_state.pop("pending_selected_kb_id", None)
if pending_id is not None:
    if "kb_sidebar_selector" in st.session_state:
        del st.session_state["kb_sidebar_selector"]
    default_index = next(
        (i for i, kb in enumerate(kb_configs) if kb["id"] == pending_id),
        0,
    )
else:
    default_index = 0

selected_kb = st.sidebar.selectbox(
    "База знаний",
    options=kb_configs,
    format_func=lambda kb: kb["name"],
    index=default_index,
    key="kb_sidebar_selector",
)

selected_kb_id = selected_kb["id"]

if st.session_state.get("kb_created_name"):
    st.success(f"База знаний «{st.session_state['kb_created_name']}» успешно создана.")
    st.session_state["kb_created_name"] = None

st.caption(
    f"ИИ-ассистент для работы с базами знаний \u2022 Текущая: {selected_kb['name']}"
)

role_label = "Администратор" if is_admin() else "Пользователь"
st.sidebar.caption(f"Роль: {role_label}")


def _visibility_display(value: str | None) -> str:
    mapping = {
        "public": "Открытый",
        "internal": "Внутренний",
        "restricted": "Ограниченный",
        "Public": "Открытый",
        "Internal": "Внутренний",
        "Restricted": "Ограниченный",
    }
    if value is None:
        return "Неизвестно"
    return mapping.get(str(value), str(value))


if is_admin():
    with st.sidebar.expander("Политика базы знаний", expanded=False):
        visibility = selected_kb.get("visibility", "unknown")
        llm_policy = selected_kb.get("llm_policy", {})
        allow_cloud = llm_policy.get("allow_cloud", False)
        allow_local = llm_policy.get("allow_local", True)

        st.markdown(f"**Видимость:** {_visibility_display(visibility)}")
        st.markdown(f"**Облачная LLM:** {'Разрешено' if allow_cloud else 'Запрещено'}")
        st.markdown(f"**Локальная LLM:** {'Разрешено' if allow_local else 'Запрещено'}")

        active_provider = get_provider_label(llm_policy)
        st.markdown(f"**Активный провайдер:** {active_provider}")

        readiness = try_resolve_llm_config(llm_policy)
        if readiness.get("configured"):
            st.markdown(f"**Настройки провайдера:** Готово")
        else:
            details = readiness.get("details", "Неизвестно").replace("\n", "  \n")
            st.markdown(f"**Настройки провайдера:** Не настроено")
            st.caption(details)


def load_analytics_chunks(kb_id: str):
    chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"
    return load_chunks(chunks_path)


def _depth_by_profile(profile_id: str | None) -> int:
    """Return a depth radio index for a given profile.

    0 = Быстрый, 1 = Сбалансированный, 2 = Глубокий.
    """
    fast_profiles = {"executive_summary", "management_brief"}
    if profile_id in fast_profiles:
        return 0
    return 1


def _render_retrieval_settings(key_prefix: str, profile_id: str | None = None) -> tuple[int, int]:
    """Render analysis depth selector + optional advanced sliders; return (top_k, candidate_k)."""
    PRESETS = {
        "Быстрый": (3, 10),
        "Сбалансированный (рекомендуется)": (5, 20),
        "Глубокий анализ": (8, 40),
    }

    suffix = profile_id or "default"
    depth = st.radio(
        "Глубина анализа",
        ["Быстрый", "Сбалансированный (рекомендуется)", "Глубокий анализ"],
        index=_depth_by_profile(profile_id),
        key=f"{key_prefix}_{suffix}_depth",
        horizontal=True,
    )

    st.caption(
        "Выберите глубину поиска по базе знаний для генерации ответа."
    )

    captions = {
        "Быстрый": "Быстрые ответы с использованием меньшего числа релевантных документов.",
        "Сбалансированный (рекомендуется)": "Рекомендуется для большинства повседневных вопросов.",
        "Глубокий анализ": "Ищет по большему количеству документов перед формированием ответа.",
    }
    st.caption(captions[depth])

    top_k, candidate_k = PRESETS[depth]

    show_advanced = False
    if is_admin():
        show_advanced = st.checkbox(
            "Показать расширенные настройки",
            value=False,
            key=f"{key_prefix}_advanced",
        )

    if show_advanced:
        st.caption("Расширенные настройки позволяют вручную настроить параметры поиска.")
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Извлекаемые фрагменты", 1, 10, top_k, key=f"{key_prefix}_top_k")
        with col2:
            candidate_k = st.slider(
                "Ширина поиска", 5, 50, candidate_k, key=f"{key_prefix}_candidate_k"
            )

    return top_k, candidate_k


def _normalize_source_url(url: str | None) -> str:
    u = (url or "").strip()
    if u.endswith("/"):
        u = u.rstrip("/")
    return u


def _format_chunk_id(chunk_id: str) -> str:
    m = re.search(r"__chunk_(\d+)$", chunk_id)
    if m:
        return f"#{m.group(1)}"
    return chunk_id


def _escape_md(text: str) -> str:
    return re.sub(r"([_*\[\]()#~`])", r"\\\1", text)


def _clean_answer_markdown(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</?p>", "", text, flags=re.IGNORECASE)
    return text


def _group_sources(sources: list[dict]) -> list[dict]:
    grouped: dict[str, dict] = {}
    for s in sources:
        url = _normalize_source_url(s.get("url"))
        key = url or s.get("source_id") or s.get("title") or s.get("chunk_id") or str(id(s))
        if key not in grouped:
            grouped[key] = {
                "title": s.get("title", "Источник без названия"),
                "url": url,
                "chunk_ids": set(),
                "min_rank": s.get("rank", 999),
            }
        grouped[key]["chunk_ids"].add(s.get("chunk_id", ""))
        grouped[key]["min_rank"] = min(grouped[key]["min_rank"], s.get("rank", 999))
    result = []
    for info in sorted(grouped.values(), key=lambda x: x["min_rank"]):
        info["chunk_ids"] = sorted(c for c in info["chunk_ids"] if c)
        result.append(info)
    return result


def _render_grouped_sources(grouped: list[dict], *, key_prefix: str = "") -> None:
    for i, info in enumerate(grouped, start=1):
        title = _escape_md(info["title"]) or "Источник без названия"
        with st.container(border=True):
            st.markdown(f"**{i}. {title}**")
            if info["url"]:
                st.link_button("Открыть источник", info["url"], key=f"{key_prefix}_src_{i}")
            if info["chunk_ids"]:
                count = len(info["chunk_ids"])
                label = "фрагмент" if count == 1 else "фрагмента" if count < 5 else "фрагментов"
                st.caption(f"{count} {label}")
                with st.expander("Технические детали", expanded=False):
                    formatted = ", ".join(_format_chunk_id(c) for c in info["chunk_ids"])
                    st.caption(f"ID фрагментов: {formatted}")


def _format_duration(ms: int | None) -> str:
    if ms is None:
        return "\u2014"
    if ms >= 60000:
        minutes = ms // 60000
        seconds = round((ms % 60000) / 1000)
        return f"{minutes} мин {seconds} с"
    if ms >= 1000:
        return f"{ms / 1000:.1f} с"
    return f"{ms} мс"


def _format_duration_value(ms: int) -> str:
    if ms >= 60000:
        minutes = ms // 60000
        seconds = round((ms % 60000) / 1000)
        return f"{minutes} мин {seconds} с"
    return f"{ms / 1000:.1f} с"


def _format_number(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def _get_feedback_label(rating: int | None) -> str:
    if rating == 1:
        return "Помог"
    if rating == -1:
        return "Не помог"
    return "Без оценки"


def _build_feedback_map(kb_id: str) -> dict[str, dict]:
    records = load_feedback(kb_id)
    fb_map: dict[str, dict] = {}
    for r in records:
        fb_map[r["interaction_id"]] = r
    return fb_map


def _get_directory_size(path: Path) -> int:
    total = 0
    if path.exists():
        for entry in path.rglob("*"):
            if entry.is_file():
                total += entry.stat().st_size
    return total


def _format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} байт"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} КБ"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / 1024 ** 2:.1f} МБ"
    return f"{size_bytes / 1024 ** 3:.1f} ГБ"


_RUSSIAN_MONTHS = [
    "", "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
]


def format_datetime_ui(dt: datetime | str | None) -> str:
    if dt is None:
        return "\u2014"
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt)
        except (ValueError, TypeError):
            return dt
    now = datetime.now(dt.tzinfo or timezone.utc)
    today = now.date()
    dt_date = dt.date()
    time_str = dt.strftime("%H:%M")
    if dt_date == today:
        return f"Сегодня, {time_str}"
    if dt_date == today - timedelta(days=1):
        return f"Вчера, {time_str}"
    month = _RUSSIAN_MONTHS[dt.month] if 1 <= dt.month <= 12 else str(dt.month)
    return f"{dt.day} {month} {dt.year}, {time_str}"


def _estimate_tokens(text_length: int) -> int:
    return max(1, round(text_length / 4))


def _format_tokens(count: int) -> str:
    return f"\u2248 {count:,}".replace(",", " ")



def _render_analytics_tab() -> None:
    st.header("Обзор базы знаний")
    st.caption(
        "Информация отображается для выбранной базы знаний. "
        "Метрики производительности рассчитываются на основе истории запросов."
    )

    chunks = load_analytics_chunks(selected_kb_id)

    if not chunks:
        st.info("База знаний ещё не проиндексирована.\n\nПосле построения индекса здесь появится аналитика.")
        return

    df = pd.DataFrame(chunks)

    source_count = len(list_sources(selected_kb_id))
    total_kbs = len(available_knowledge_bases())
    total_chunks = len(df)

    st.subheader("Общая информация")
    c1, c2, c3 = st.columns(3)
    c1.metric("Баз знаний", total_kbs)
    c2.metric("Источников", source_count)
    c3.metric("Фрагментов", total_chunks)

    st.subheader("Объём хранилища")
    kb_data_size = _get_directory_size(kb_data_dir(selected_kb_id))
    all_kbs_size = sum(
        _get_directory_size(kb_data_dir(cfg["id"]))
        for cfg in (load_knowledge_base(p) for p in available_knowledge_bases())
    )
    vector_size = _get_directory_size(kb_vectorstore_dir(selected_kb_id))
    raw_size = _get_directory_size(kb_raw_dir(selected_kb_id))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Выбранная база знаний", _format_bytes(kb_data_size))
    c2.metric("Все базы знаний", _format_bytes(all_kbs_size))
    c3.metric("Векторный индекс", _format_bytes(vector_size))
    c4.metric("Исходные документы", _format_bytes(raw_size))

    st.subheader("Статистика корпуса")
    doc_text_lengths = df.groupby("source_id")["text_length"].sum()
    total_tokens = _estimate_tokens(doc_text_lengths.sum())
    avg_doc_tokens = _estimate_tokens(int(doc_text_lengths.mean())) if len(doc_text_lengths) > 0 else 0
    avg_chunk_tokens = _estimate_tokens(int(df["text_length"].mean()))
    max_doc_tokens = _estimate_tokens(int(doc_text_lengths.max())) if len(doc_text_lengths) > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Оценка корпуса, токены", _format_tokens(total_tokens))
    c2.metric("Средний документ, токены", _format_tokens(avg_doc_tokens))
    c3.metric("Средний чанк, токены", _format_tokens(avg_chunk_tokens))
    c4.metric("Максимальный размер документа, токены", _format_tokens(max_doc_tokens))

    st.subheader("Производительность")
    history = load_history(selected_kb_id, limit=None)
    durations = [
        h["metadata"]["duration_ms"]
        for h in history
        if h.get("metadata", {}).get("duration_ms") is not None
    ]

    query_count = len(history)

    if query_count == 0:
        c1, = st.columns(1)
        c1.metric("Обработано запросов", 0)
    elif query_count == 1:
        last_duration = durations[0] if durations else None
        c1, c2 = st.columns(2)
        c1.metric("Обработано запросов", 1)
        c2.metric("Последний ответ", _format_duration(last_duration) if last_duration is not None else "Нет данных")
    else:
        avg_duration = int(sum(durations) / len(durations))
        min_duration = min(durations)
        max_duration = max(durations)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Обработано запросов", query_count)
        c2.metric("Среднее время ответа", _format_duration(avg_duration))
        c3.metric("Минимальное время ответа", _format_duration(min_duration))
        c4.metric("Максимальное время ответа", _format_duration(max_duration))

    st.subheader("Источники")
    sr = df.copy()
    sr["url_display"] = sr["url"].fillna("")
    source_summary = (
        sr.groupby(["source_id", "title", "url_display"])
        .agg(
            chunk_count=("chunk_id", "count"),
            total_bytes=("text_length", "sum"),
        )
        .reset_index()
        .rename(columns={
            "title": "Источник",
            "url_display": "URL",
            "chunk_count": "Чанков",
        })
        .sort_values("Чанков", ascending=False)
    )
    source_summary["Токенов"] = source_summary["total_bytes"].apply(
        lambda b: _format_number(_estimate_tokens(b))
    )
    source_summary["Размер"] = source_summary["total_bytes"].apply(_format_bytes)

    display = source_summary[["Источник", "URL", "Чанков", "Размер", "Токенов"]].copy()
    display["URL"] = display["URL"].replace("", "\u2014")

    st.dataframe(display, width="stretch", hide_index=True)


LOCK_STALE_THRESHOLD_SECONDS = 1800


def _index_progress_path(kb_id: str) -> Path:
    return kb_reports_dir(kb_id) / "index_progress.json"


def _index_lock_path(kb_id: str) -> Path:
    return kb_reports_dir(kb_id) / "index.lock"


def _write_index_progress(kb_id: str, data: dict) -> None:
    path = _index_progress_path(kb_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = {}
    if path.exists():
        try:
            base = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    base.update(data)
    base["updated_at"] = datetime.now(timezone.utc).isoformat()
    if "kb_id" not in base:
        base["kb_id"] = kb_id
    path.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_index_progress(kb_id: str) -> dict:
    path = _index_progress_path(kb_id)
    if not path.exists():
        return {"status": "idle"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"status": "idle"}


def _is_indexing_locked(kb_id: str) -> bool:
    lock_path = _index_lock_path(kb_id)
    if not lock_path.exists():
        return False
    try:
        created = datetime.fromisoformat(lock_path.read_text(encoding="utf-8").strip())
        age = (datetime.now(timezone.utc) - created).total_seconds()
        if age > LOCK_STALE_THRESHOLD_SECONDS:
            lock_path.unlink()
            _write_index_progress(kb_id, {"status": "stale", "error": "Предыдущая индексация была прервана."})
            return False
        return True
    except (ValueError, OSError):
        try:
            lock_path.unlink()
        except OSError:
            pass
        return False


def _count_ocr_documents(kb_id: str) -> int:
    report_path = kb_reports_dir(kb_id) / "ingest_report.json"
    if not report_path.exists():
        return 0
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return sum(
            1 for f in report.get("files", [])
            if f.get("ocr_used") and f["status"] == "processed"
        )
    except (json.JSONDecodeError, OSError):
        return 0


def _format_duration_ms(ms: int | None) -> str:
    if ms is None:
        return "\u2014"
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.0f} \u0441"
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes} \u043c\u0438\u043d {secs} \u0441"


def _start_index_job(kb_id: str) -> None:
    lock_path = _index_lock_path(kb_id)
    lock_path.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")

    job_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    _write_index_progress(kb_id, {
        "job_id": job_id, "kb_id": kb_id,
        "status": "queued", "stage": "preparing",
        "stage_label": "\u041f\u043e\u0434\u0433\u043e\u0442\u043e\u0432\u043a\u0430",
        "progress": 0.0, "processed": 0, "total": 0,
        "current_file": None, "message": "\u0417\u0430\u043f\u0443\u0441\u043a \u0438\u043d\u0434\u0435\u043a\u0441\u0430\u0446\u0438\u0438",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None, "last_run_at": None,
        "duration_ms": None, "processed_files": 0,
        "total_chunks": 0, "ocr_documents": 0, "error": None,
    })

    thread = threading.Thread(target=_run_index_job, args=(kb_id,), daemon=True)
    thread.start()


def _run_index_job(kb_id: str) -> None:
    lock_path = _index_lock_path(kb_id)
    try:
        _write_index_progress(kb_id, {"status": "running"})

        result = run_pipeline(
            kb_id,
            progress_callback=lambda d: _write_index_progress(kb_id, d),
        )

        duration_ms = int((result.get("duration_seconds") or 0) * 1000)
        ocr_count = _count_ocr_documents(kb_id)
        pfiles = result.get("processed_files", 0)
        tchunks = result.get("total_chunks", 0)

        # Read ingest_report for partial failure counts
        failed_files = 0
        ingest_report_path = kb_reports_dir(kb_id) / "ingest_report.json"
        if ingest_report_path.exists():
            try:
                ir = json.loads(ingest_report_path.read_text(encoding="utf-8"))
                failed_files = (
                    ir.get("failed", 0)
                    + ir.get("skipped_unsupported", 0)
                    + ir.get("empty_documents", 0)
                )
            except (json.JSONDecodeError, OSError):
                pass

        progress = _load_index_progress(kb_id)
        last_version = int(progress.get("index_version") or 0)
        index_version = last_version + 1

        _write_index_progress(kb_id, {
            "status": "done", "stage": "done",
            "stage_label": "\u0417\u0430\u0432\u0435\u0440\u0448\u0435\u043d\u043e",
            "progress": 1.0, "message": None,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "last_run_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": duration_ms,
            "processed_files": pfiles, "total_chunks": tchunks,
            "failed_files": failed_files,
            "ocr_documents": ocr_count, "error": None,
            "index_version": index_version,
        })
    except Exception as e:
        _write_index_progress(kb_id, {
            "status": "error", "stage": "error",
            "stage_label": "\u041e\u0448\u0438\u0431\u043a\u0430",
            "progress": None, "error": str(e),
            "message": str(e),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })
    finally:
        try:
            if lock_path.exists():
                lock_path.unlink()
        except OSError:
            pass


def _load_source_processing_map(kb_id: str) -> dict[str, dict]:
    """Build {source_filename: {status, error}} from ingest_report and chunks.jsonl.
    Status values: indexed, parse_error, unsupported, empty_document, pending.
    """
    chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"
    chunked_sources: set[str] = set()
    if chunks_path.exists():
        try:
            with chunks_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if chunk.get("status") == "chunked":
                        sid = chunk.get("source_id") or chunk.get("filename")
                        if sid:
                            chunked_sources.add(sid)
        except (OSError, json.JSONDecodeError):
            pass

    result: dict[str, dict] = {}
    report_path = kb_reports_dir(kb_id) / "ingest_report.json"
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            for entry in report.get("files", []):
                fname = Path(entry.get("file", "")).name
                entry_status = entry.get("status")
                if fname in chunked_sources:
                    result[fname] = {"status": "indexed", "error": None}
                elif entry_status in ("parse_error", "chunk_error"):
                    result[fname] = {"status": "parse_error", "error": entry.get("error")}
                elif entry_status == "unsupported":
                    result[fname] = {"status": "unsupported", "error": entry.get("error")}
                elif entry_status == "empty_document":
                    result[fname] = {"status": "empty_document", "error": entry.get("error")}
                else:
                    result[fname] = {"status": "pending", "error": None}
        except (json.JSONDecodeError, OSError):
            pass

    return result


def _short_source_error(error_str: str | None) -> str:
    if not error_str:
        return "неизвестная ошибка"
    lower = error_str.lower()
    if "tesseract" in lower:
        return "OCR недоступен: Tesseract не найден"
    if "pytesseract" in lower:
        return "OCR недоступен: pytesseract не установлен"
    if "empty" in lower or "пуст" in lower:
        return "пустой документ"
    if "parse" in lower or "парс" in lower:
        return "ошибка парсинга"
    if "unsupported" in lower:
        return "неподдерживаемый формат"
    return error_str[:80]


def _render_single_source_row(s: "KnowledgeSource", kb_id: str, has_chunks: bool, key_prefix: str) -> None:
    c1, c2, c3, c4, c5, c6 = st.columns([2.5, 1, 1, 2, 1.5, 0.8])
    with c1:
        st.markdown(f"**{s.title}**" if s.title != s.filename else s.filename)
        st.caption(format_datetime_ui(s.created_at))
    with c2:
        st.markdown(s.source_type)
    with c3:
        st.markdown(_format_bytes(s.size_bytes))
    with c4:
        if s.source_url:
            display_url = s.source_url if len(s.source_url) < 45 else s.source_url[:42] + "..."
            st.markdown(display_url)
        else:
            st.markdown("Файл")
    with c5:
        proc_status = s.extra.get("_proc_status")
        proc_error = s.extra.get("_proc_error")
        if proc_status == "indexed":
            st.markdown("Проиндексирован")
        elif proc_status == "parse_error":
            st.markdown(f"Ошибка обработки: {_short_source_error(proc_error)}")
        elif proc_status == "unsupported":
            st.markdown("Пропущен: неподдерживаемый формат")
        elif proc_status == "empty_document":
            st.markdown("Пропущен: пустой документ")
        else:
            st.markdown("Ожидает индексации")
    with c6:
        if st.button("", icon=":material/delete:", key=f"{key_prefix}_del_{s.filename}", help="Удалить источник"):
            result = delete_source(kb_id, s.filename)
            if result["status"] == "ok":
                if has_chunks:
                    st.toast("Источник удалён. Изменения вступят в силу после повторной индексации.")
                else:
                    st.toast(f"Удалён: {s.title}")
                st.rerun()
            else:
                st.error(result.get("error", "Ошибка удаления"))


def _render_source_queue(kb_id: str) -> None:
    st.divider()
    st.subheader("Очередь источников знаний")
    sources = list_sources(kb_id)
    if not sources:
        st.info("Нет источников знаний.\n\nЗагрузите файл или добавьте ссылку, чтобы начать формирование базы знаний.")
        return

    # Attach processing status from reports/chunks (not from KnowledgeSource fields)
    proc_map = _load_source_processing_map(kb_id)
    for s in sources:
        info = proc_map.get(s.filename)
        if info:
            s.extra["_proc_status"] = info["status"]
            s.extra["_proc_error"] = info["error"]
        else:
            s.extra["_proc_status"] = "pending"
            s.extra["_proc_error"] = None

    kb_status = get_knowledge_base_status(kb_id)
    has_chunks = kb_status["has_chunks"]
    total_size = sum(s.size_bytes for s in sources)
    url_count = sum(1 for s in sources if s.is_url)
    file_count = sum(1 for s in sources if not s.is_url)

    st.markdown(
        f"Всего источников: {len(sources)}  •  "
        f"Ссылок: {url_count}  •  "
        f"Файлов: {file_count}  •  "
        f"Размер: {_format_bytes(total_size)}"
    )

    header_cols = st.columns([2.5, 1, 1, 2, 1.5, 0.8])
    header_labels = ["Название", "Тип", "Размер", "Источник", "Статус", ""]
    for col, label in zip(header_cols, header_labels):
        col.markdown(f"**{label}**")

    show_sources = sources[:20]
    for s in show_sources:
        _render_single_source_row(s, kb_id, has_chunks, "queue")

    if len(sources) > 20:
        with st.expander(f"Показать все ({len(sources)} источников)"):
            for s in sources[20:]:
                _render_single_source_row(s, kb_id, has_chunks, "queue_all")


_STAGES = [
    ("preparing", "Подготовка"),
    ("parse", "Парсинг документов"),
    ("embed", "Создание эмбеддингов"),
    ("index", "Обновление векторной базы"),
]


def _render_stage_progress(stage: str, stage_label: str) -> None:
    found_current = False
    for sid, slabel in _STAGES:
        if sid == stage:
            found_current = True
            st.markdown(f"\u25b6 {slabel}")
        elif found_current:
            st.markdown(f"\u25cb {slabel}")
        else:
            st.markdown(f"\u2713 {slabel}")


def _render_completion_summary(progress: dict, sources: list, success: bool = True) -> None:
    pfiles = progress.get("processed_files", 0)
    tchunks = progress.get("total_chunks", 0)
    failed_files = progress.get("failed_files", 0)
    ocr_docs = progress.get("ocr_documents", 0)
    dur = progress.get("duration_ms")
    idx_ver = progress.get("index_version")
    url_count = sum(1 for s in sources if s.is_url)
    file_count = sum(1 for s in sources if not s.is_url)

    if tchunks > 0:
        st.success("Индексация завершена.")
    else:
        st.error("Индексация завершилась без созданных фрагментов.")
    if failed_files > 0 and tchunks > 0:
        st.info(f"Не обработано источников: {failed_files}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Обработано файлов", pfiles)
    c2.metric("Создано фрагментов", _format_number(tchunks))
    c3.metric("Версия индекса", idx_ver or 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Всего источников", len(sources))
    c2.metric("Ссылок", url_count)
    c3.metric("Файлов", file_count)
    c4.metric("OCR-документов", ocr_docs)

    if dur is not None:
        st.metric("Время обработки", _format_duration_ms(dur))

    last_run = progress.get("last_run_at")
    if last_run:
        st.caption(f"Последняя индексация: {format_datetime_ui(last_run)}")


def _render_indexing_ui(kb_id: str) -> None:
    locked = _is_indexing_locked(kb_id)
    progress = _load_index_progress(kb_id)
    pstatus = progress.get("status", "idle")
    kb_status = get_knowledge_base_status(kb_id)
    raw_count = kb_status["raw_count"]
    sources = list_sources(kb_id)

    st.subheader("Индексация базы знаний")

    if pstatus in ("queued", "running") and locked:
        _render_indexing_fragment(kb_id)
        return

    if pstatus == "done":
        _render_completion_summary(progress, sources, success=True)

        if raw_count > 0:
            if st.button("Запустить индексацию", type="primary", key="idx_btn_done"):
                _start_index_job(kb_id)
                st.rerun()

    elif pstatus == "outdated":
        _render_completion_summary(progress, sources, success=False)

        st.warning("Индекс устарел. Добавлены новые источники. Запустите индексацию для их добавления в поиск.")

        if raw_count > 0:
            if st.button("Запустить индексацию", type="primary", key="idx_btn_outdated"):
                _start_index_job(kb_id)
                st.rerun()

    elif pstatus == "error":
        err = progress.get("error", "Неизвестная ошибка")
        st.error(f"Ошибка индексации: {err}")
        if raw_count > 0:
            if st.button("Запустить индексацию", type="primary", key="idx_btn_error"):
                _start_index_job(kb_id)
                st.rerun()

    elif pstatus == "stale":
        st.warning("Предыдущая индексация была прервана.")
        err = progress.get("error")
        if err:
            st.caption(err)
        if raw_count > 0:
            if st.button("Запустить индексацию", type="primary", key="idx_btn_stale"):
                _start_index_job(kb_id)
                st.rerun()

    else:
        if locked:
            st.button("Запустить индексацию", disabled=True, key="idx_btn_locked", help="Индексация уже выполняется для этой базы знаний")
        elif raw_count == 0:
            st.info("Загрузите источники знаний перед индексацией.")
            st.button("Запустить индексацию", disabled=True, key="idx_btn_empty")
        else:
            if st.button("Запустить индексацию", type="primary", key="idx_btn_idle"):
                _start_index_job(kb_id)
                st.rerun()


@st.fragment(run_every=2.0)
def _render_indexing_fragment(kb_id: str) -> None:
    locked = _is_indexing_locked(kb_id)
    progress = _load_index_progress(kb_id)
    pstatus = progress.get("status", "idle")

    if pstatus in ("queued", "running") and locked:
        stage = progress.get("stage", "preparing")
        stage_label = progress.get("stage_label", "Подготовка")
        pct = progress.get("progress")
        processed = progress.get("processed")
        total = progress.get("total")
        current_file = progress.get("current_file")
        message = progress.get("message")

        st.markdown("**Ход выполнения:**")
        _render_stage_progress(stage, stage_label)

        if pct is not None:
            st.progress(min(pct, 1.0))
            st.caption(f"{pct * 100:.0f}%")

        if current_file:
            st.markdown(f"**Текущий источник:** {current_file}")
        if processed is not None and total:
            st.markdown(f"**Обработано:** {processed} из {total}")
        if message:
            st.caption(f"Сообщение: {message}")

        st.button("Запустить индексацию", disabled=True, key="idx_btn_running")
        return

    # Transitioned out of active state — render static summary to prevent blank section
    # (parent may have already returned)
    if pstatus == "done":
        _render_completion_summary(progress, list_sources(kb_id), success=True)
        return
    if pstatus == "outdated":
        _render_completion_summary(progress, list_sources(kb_id), success=False)
        return
    if pstatus == "error":
        err = progress.get("error", "Неизвестная ошибка")
        st.error(f"Ошибка индексации: {err}")
        return
    if pstatus == "stale":
        st.warning("Предыдущая индексация была прервана.")
        err = progress.get("error")
        if err:
            st.caption(err)
        return

    # idle — no content (parent renders the full idle UI)


def _render_kb_management_tab() -> None:
    st.header("Управление базами знаний")

    st.subheader("Текущая база знаний")
    st.markdown(f"**ID:** `{selected_kb_id}`")
    st.markdown(f"**Название:** {selected_kb.get('name', '\u2014')}")
    st.markdown(f"**Видимость:** {_visibility_display(selected_kb.get('visibility'))}")

    llm_policy = selected_kb.get("llm_policy", {})
    st.markdown(f"**Облачная LLM:** {'Разрешено' if llm_policy.get('allow_cloud') else 'Запрещено'}")
    st.markdown(f"**Локальная LLM:** {'Разрешено' if llm_policy.get('allow_local') else 'Запрещено'}")

    sources = list_sources(selected_kb_id)
    source_count = len(sources)
    status = get_knowledge_base_status(selected_kb_id)
    chunks_path = kb_processed_dir(selected_kb_id) / "chunks.jsonl"
    chunk_count = 0
    if chunks_path.exists():
        try:
            with chunks_path.open(encoding="utf-8") as f:
                chunk_count = sum(1 for l in f if l.strip())
        except (OSError, json.JSONDecodeError):
            chunk_count = 0

    kb_data_size = _format_bytes(_get_directory_size(kb_data_dir(selected_kb_id)))

    pstatus = _load_index_progress(selected_kb_id).get("status", "idle")

    if pstatus in ("queued", "running"):
        status_label = "Индексация"
    elif chunk_count > 0 and status["has_vectorstore"]:
        status_label = "Готова"
    elif source_count > 0:
        status_label = "Ожидает индексации"
    else:
        status_label = "Нет источников"

    st.subheader("Статус базы знаний")
    scol1, scol2, scol3, scol4 = st.columns(4)
    scol1.metric("Источников", source_count)
    scol2.metric("Фрагментов", chunk_count)
    scol3.metric("Размер базы", kb_data_size)
    scol4.metric("Статус", status_label)

    # Check for partial failures from ingest report
    ingest_report_path = kb_reports_dir(selected_kb_id) / "ingest_report.json"
    if ingest_report_path.exists():
        try:
            report = json.loads(ingest_report_path.read_text(encoding="utf-8"))
            failed_count = (
                report.get("failed", 0)
                + report.get("skipped_unsupported", 0)
                + report.get("empty_documents", 0)
            )
            if failed_count > 0 and chunk_count > 0:
                st.warning(f"Не обработано источников: {failed_count}")
            elif failed_count > 0 and chunk_count == 0:
                st.error("Индексация завершилась без созданных фрагментов.")
        except (json.JSONDecodeError, OSError):
            pass

    st.divider()

    st.subheader("Источники знаний")
    st.caption("Поддерживаемые форматы: txt, md, pdf, docx, csv, xlsx, png, jpg, jpeg, tif, tiff, bmp, html")

    if "kb_uploader_key_version" not in st.session_state:
        st.session_state["kb_uploader_key_version"] = 0
    if "kb_upload_success" not in st.session_state:
        st.session_state["kb_upload_success"] = None

    if st.session_state["kb_upload_success"]:
        st.success(st.session_state["kb_upload_success"])
        st.session_state["kb_upload_success"] = None

    uploaded_files = st.file_uploader(
        "Выберите файлы для загрузки",
        type=["txt", "md", "pdf", "docx", "csv", "xlsx", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        accept_multiple_files=True,
        key=f"kb_uploader_{st.session_state['kb_uploader_key_version']}",
    )

    if uploaded_files and st.button("Загрузить файлы", key="kb_upload_btn"):
        results = save_uploaded_files(selected_kb_id, uploaded_files)
        saved = [r for r in results if r["status"] == "saved"]
        skipped = [r for r in results if r["status"] == "skipped"]
        errors = [r for r in results if r["status"] == "error"]

        if saved:
            st.session_state["kb_upload_success"] = f"Загружено: {len(saved)} файл(ов)."
        for r in skipped:
            st.warning(f"Пропущен: {r['name']} \u2014 {r['reason']}")
        for r in errors:
            st.error(f"Ошибка: {r['name']} \u2014 {r['reason']}")

        if saved:
            st.session_state["kb_uploader_key_version"] += 1
            st.rerun()

    st.divider()
    st.subheader("Добавить ссылку")
    st.caption("Скачайте документ по URL для последующей индексации.")

    url = st.text_input("URL документа", placeholder="https://www.cbr.ru/...", key="kb_url_input")
    if st.button("Загрузить по ссылке", key="kb_url_btn"):
        if not url.strip():
            st.warning("Введите URL.")
        else:
            result = download_url(selected_kb_id, url.strip())
            if result["status"] == "saved":
                size_str = _format_bytes(result["size_bytes"])
                st.success(f"Загружен: {result['name']} ({result['content_type']}, {size_str})")
                st.caption(f"Источник: {url}")
                st.info('Запустите индексацию, чтобы сделать источники знаний доступными для поиска.')
                st.rerun()
            elif result["status"] == "skipped":
                st.info(f"Эта ссылка уже добавлена в базу знаний.")
            elif result["status"] == "error":
                st.error(result.get("error", "Неизвестная ошибка"))
            else:
                st.warning(f"Пропущен: {result.get('error', 'Неизвестная причина')}")

    _render_source_queue(selected_kb_id)

    _render_indexing_ui(selected_kb_id)
    st.divider()

    with st.expander("Создать базу знаний", expanded=False):
        new_id = st.text_input(
            "ID базы знаний",
            placeholder="my_knowledge_base",
            key="kb_new_id",
            help="Только a-z, 0-9, дефис, подчёркивание. Будет приведён к нижнему регистру.",
        )
        new_name = st.text_input("Отображаемое название", placeholder="My Knowledge Base", key="kb_new_name")
        new_desc = st.text_area("Описание", placeholder="Описание базы знаний", key="kb_new_desc")

        vis_map = {"Открытый": "public", "Внутренний": "internal", "Ограниченный": "restricted"}
        new_visibility_label = st.selectbox(
            "Видимость",
            options=list(vis_map.keys()),
            index=1,
            key="kb_new_vis",
        )

        col_cloud, col_local = st.columns(2)
        with col_cloud:
            new_allow_cloud = st.checkbox("Разрешить облачную LLM", value=False, key="kb_new_cloud")
        with col_local:
            new_allow_local = st.checkbox("Разрешить локальную LLM", value=True, key="kb_new_local")

        if st.button("Создать", type="primary", key="kb_create_btn"):
            if not new_id.strip():
                st.error("ID базы знаний обязателен.")
            elif not new_name.strip():
                st.error("Отображаемое название обязательно.")
            else:
                sanitized = sanitize_kb_id(new_id)
                if not sanitized:
                    st.error("ID содержит только недопустимые символы.")
                else:
                    try:
                        cfg = create_knowledge_base(
                            kb_id=sanitized,
                            name=new_name.strip(),
                            description=new_desc.strip(),
                            visibility=vis_map[new_visibility_label],
                            allow_cloud=new_allow_cloud,
                            allow_local=new_allow_local,
                        )
                        ensure_knowledge_base_dirs(sanitized)
                        st.session_state["kb_created_name"] = cfg["name"]
                        st.session_state["pending_selected_kb_id"] = sanitized
                        st.rerun()
                    except FileExistsError:
                        st.error(f"База знаний \u00ab{sanitized}\u00bb уже существует.")
                    except ValueError as e:
                        st.error(str(e))
                    except Exception as e:
                        st.error(f"Ошибка: {e}")

    st.divider()
    with st.expander("Удаление базы знаний", expanded=False):
        st.warning(
            "\u26a0\ufe0f Удаление базы знаний необратимо.\n\n"
            "Будут удалены:\n"
            "\u2022 конфигурация базы знаний\n"
            "\u2022 все загруженные источники\n"
            "\u2022 векторный индекс\n"
            "\u2022 история запросов\n"
            "\u2022 пользовательские оценки\n"
            "\u2022 LLM-оценки\n\n"
            "Это действие нельзя отменить."
        )

        if not st.session_state.get("kb_delete_pending"):
            confirmation = st.text_input(
                "Введите ID базы знаний для подтверждения удаления:",
                key="kb_delete_confirm",
            )
            if st.button(
                "Удалить базу знаний",
                type="primary",
                disabled=(confirmation != selected_kb_id),
                key="kb_delete_btn",
            ):
                st.session_state["kb_delete_pending"] = True
                st.rerun()
        else:
            st.markdown("### Вы действительно хотите удалить базу знаний?")
            st.markdown("Это действие необратимо.")
            st.markdown("Будут удалены:")
            st.markdown("- конфигурация")
            st.markdown("- источники знаний")
            st.markdown("- индекс")
            st.markdown("- история запросов")
            st.markdown("- пользовательские оценки")
            st.markdown("- результаты LLM-оценки")

            col1, col2 = st.columns(2)
            if col1.button("Отмена", key="kb_delete_cancel"):
                st.session_state["kb_delete_pending"] = False
                if "kb_delete_confirm" in st.session_state:
                    del st.session_state["kb_delete_confirm"]
                st.rerun()
            if col2.button("Удалить окончательно", type="primary", key="kb_delete_final"):
                result = delete_knowledge_base(selected_kb_id)
                if result["status"] == "ok":
                    st.success("База знаний удалена.")
                    for key in ("kb_delete_confirm", "kb_delete_pending"):
                        if key in st.session_state:
                            del st.session_state[key]
                    st.rerun()
                else:
                    st.error(result.get("error", "Ошибка удаления"))


def _render_eval_tab() -> None:

    def _fmt_lb_score(comp: dict) -> str:
        if comp.get("available") and comp.get("score") is not None:
            return f"{comp['score']:.0%}"
        return "—"

    st.header("Оценка качества")
    st.caption(
        "Сводная оценка качества строится на данных поиска, "
        "LLM-оценки и пользовательской обратной связи."
    )

    eval_dir = kb_reports_dir(selected_kb_id)
    retrieval_results = load_eval_results(eval_dir)
    if all(v is None for v in retrieval_results.values()):
        retrieval_results = load_eval_results()

    mrr_values = [
        data["metrics"]["mrr"]
        for data in retrieval_results.values()
        if data is not None
    ]

    llm_eval = compute_llm_eval_component(selected_kb_id)
    user_score = qd_compute_user_score(selected_kb_id)

    retrieval_score = round(max(mrr_values) * 100) if mrr_values else None
    generation_score = round(llm_eval["score"] * 100) if llm_eval.get("available") else None
    user_val = round(user_score["score"] * 100) if user_score.get("available") else None

    available_scores = [
        (retrieval_score, 0.3),
        (generation_score, 0.5),
        (user_val, 0.2),
    ]
    available_weights = [w for s, w in available_scores if s is not None]
    available_values = [s for s, _ in available_scores if s is not None]
    total_weight = sum(available_weights)

    if total_weight > 0:
        overall_score = int(sum(v * w for v, w in zip(available_values, available_weights)) / total_weight)
        partial_caption = total_weight < 1.0
    else:
        overall_score = None
        partial_caption = False

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Общий показатель качества", f"{overall_score} / 100" if overall_score is not None else "Нет данных")
    c2.metric("Качество поиска", f"{retrieval_score} / 100" if retrieval_score is not None else "Нет данных")
    c3.metric("Качество генерации", f"{generation_score} / 100" if generation_score is not None else "Нет данных")
    c4.metric("Оценка пользователей", f"{user_val} / 100" if user_val is not None else "Нет данных")

    if overall_score is not None:
        caption_parts = ["Весовая модель: генерация \u2014 50%, поиск \u2014 30%, пользователи \u2014 20%"]
        if partial_caption:
            caption_parts.append("Оценка рассчитана по доступным данным.")
        if retrieval_score is not None and mrr_values:
            best_mrr = max(mrr_values)
            caption_parts.append(f"Качество поиска на основе лучшего MRR: {best_mrr:.3f}")
        st.caption(" \u2022 ".join(caption_parts))
    else:
        st.info("Недостаточно данных для оценки качества.\n\nПосле индексации, запросов и оценок пользователей показатели будут рассчитаны автоматически.")

    st.divider()
    st.subheader("Последние оценки пользователей")
    fb_stats = summarize_feedback(kb_id=selected_kb_id)
    if fb_stats["total"] == 0:
        st.info("Пользовательские оценки пока отсутствуют.\n\nПосле получения первых отзывов здесь появится статистика.")
    else:
        fb_rows = [
            {
                "Дата": r.get("created_at", "")[:16],
                "Запрос": "",
                "Оценка": "Помог" if r.get("rating") == 1 else "Не помог",
                "Комментарий": (r.get("comment", "") or "")[:80],
            }
            for r in sorted(
                load_feedback(selected_kb_id),
                key=lambda x: x.get("created_at", ""),
                reverse=True,
            )[:20]
        ]
        fb_map = {r["interaction_id"]: r for r in load_feedback(selected_kb_id)}
        history_for_fb = load_history(selected_kb_id, limit=100)
        interaction_map = {h["id"]: h for h in history_for_fb}
        for row in fb_rows:
            iid = None
            for r in load_feedback(selected_kb_id):
                if r.get("created_at", "")[:16] == row["Дата"]:
                    iid = r["interaction_id"]
                    break
            if iid and iid in interaction_map:
                row["Запрос"] = interaction_map[iid].get("question", "")[:60]

        st.dataframe(fb_rows, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Запросы, требующие внимания")
    history_for_review = load_history(selected_kb_id, limit=100)
    fb_all = load_feedback(selected_kb_id)
    fb_map_review = {r["interaction_id"]: r for r in fb_all}

    review_rows = []
    for h_item in history_for_review:
        reasons = []
        meta = h_item.get("metadata", {}) or {}
        duration = meta.get("duration_ms") or meta.get("total_ms")
        sources = h_item.get("sources") or []

        fb = fb_map_review.get(h_item["id"])
        rating = fb.get("rating") if fb else None
        if rating == -1:
            reasons.append("Отрицательная оценка")

        top_k_val = meta.get("top_k")
        threshold = SLOW_REQUEST_THRESHOLDS.get(top_k_val, 35000)
        if duration is not None and duration > threshold:
            reasons.append(
                f"Высокая задержка ({_format_duration_value(duration)} > "
                f"{_format_duration_value(threshold)})"
            )

        if not sources:
            reasons.append("Нет источников")

        if not reasons:
            continue

        review_rows.append({
            "Дата": h_item.get("created_at", "")[:16],
            "Запрос": h_item.get("question", "")[:55],
            "Причина": ", ".join(reasons),
            "Время ответа": _format_duration(duration) if duration is not None else "\u2014",
            "Оценка": "Помог" if rating == 1 else ("Не помог" if rating == -1 else "\u2014"),
        })

    if not review_rows:
        st.caption("Запросов, требующих внимания, пока нет.")
    else:
        st.dataframe(review_rows, width="stretch", hide_index=True)

    st.divider()
    with st.expander("Подробная диагностика", expanded=False):
        st.markdown("### Лидерборд баз знаний")
        from src.leaderboard import compute_leaderboard
        lb = compute_leaderboard()
        if not lb:
            st.caption("Нет баз знаний для сравнения.")
        else:
            lb_rows = []
            for r in lb:
                comp = r["composite"]
                cov = (
                    f"{comp['filled_weight']:.0%}"
                    if comp.get("available") else "—"
                )
                lb_rows.append({
                    "База знаний": r["kb_name"],
                    "Сводный балл": _fmt_lb_score(r["composite"]),
                    "Покрытие": cov,
                    "Экспертная": _fmt_lb_score(r["expert"]),
                    "LLM-оценка": _fmt_lb_score(r["llm_eval"]),
                    "Пользователи": _fmt_lb_score(r["user"]),
                    "Запросов": r["history_count"],
                    "Оценок": r["feedback_count"],
                    "LLM-оценок": r["llm_eval_count"],
                })
            st.dataframe(lb_rows, width="stretch")

        st.markdown("### Метрики поиска")

        if all(v is None for v in retrieval_results.values()):
            st.warning("Файлы с результатами оценки не найдены. Запустите скрипты оценки.")
        else:
            metrics_rows = []
            for name, data in retrieval_results.items():
                if data is not None:
                    m = data["metrics"]
                    metrics_rows.append({
                        "Метод": name,
                        "Hit@1": m["hit_at_1"],
                        "Hit@3": m["hit_at_3"],
                        "Hit@5": m["hit_at_5"],
                        "MRR": m["mrr"],
                        "Средний ранг": m["mean_first_relevant_rank"],
                        "Запросы": m["total_queries"],
                    })
                else:
                    metrics_rows.append({
                        "Метод": name,
                        "Hit@1": None, "Hit@3": None, "Hit@5": None,
                        "MRR": None, "Средний ранг": None, "Запросы": None,
                    })

            st.dataframe(metrics_rows, width="stretch")

            with st.expander("Детализация по запросам"):
                for method_name in ["Dense", "BM25", "Hybrid", "Reranked"]:
                    data = retrieval_results[method_name]
                    with st.expander(f"{method_name}"):
                        if data is None:
                            st.warning(f"Файл не найден для метода {method_name}.")
                            continue
                        for q in data["queries"]:
                            label = f"{q['id']} \u2014 {q['category']}"
                            with st.expander(label):
                                st.markdown(f"**Запрос:** {q['query']}")
                                expected = ", ".join(q["expected_source_ids"])
                                st.markdown(f"**Ожидаемые ID источников:** `{expected}`")
                                st.markdown(f"**Ранг первого релевантного:** {q['first_relevant_rank']}")
                                top5_rows = []
                                for r in q["top_5"]:
                                    title = r["title"]
                                    if len(title) > 60:
                                        title = title[:60] + "\u2026"
                                    top5_rows.append({
                                        "Ранг": r["rank"],
                                        "ID источника": r["source_id"],
                                        "Название": title,
                                        "Оценка": _fmt_score(r),
                                    })
                                st.dataframe(top5_rows, width="stretch")

        st.markdown("### Оценка ответов")
        answer_data = load_answer_eval_results(eval_dir)
        if answer_data is None:
            answer_data = load_answer_eval_results()
        if answer_data is None:
            st.warning(
                "Файл с оценкой ответов не найден. Запустите `python -m src.eval_answers`."
            )
        else:
            s = answer_data["summary"]
            queries = answer_data["queries"]
            annotated = sum(
                1 for q in queries
                if q["annotation"]["grounded"] is not None
                or q["annotation"]["completeness"] is not None
                or q["annotation"]["usefulness"] is not None
            )
            grounded_true = sum(1 for q in queries if q["annotation"]["grounded"] is True)
            grounded_total = sum(1 for q in queries if q["annotation"]["grounded"] is not None)
            grounded_pct = f"{100 * grounded_true // grounded_total}%" if grounded_total > 0 else "\u2014"
            comp_vals = [
                q["annotation"]["completeness"]
                for q in queries if q["annotation"]["completeness"] is not None
            ]
            avg_comp = f"{sum(comp_vals) / len(comp_vals):.1f}" if comp_vals else "\u2014"
            use_vals = [
                q["annotation"]["usefulness"]
                for q in queries if q["annotation"]["usefulness"] is not None
            ]
            avg_use = f"{sum(use_vals) / len(use_vals):.1f}" if use_vals else "\u2014"

            cols = st.columns(7)
            cols[0].metric("Всего", s["total"])
            cols[1].metric("Выполнено", s["completed"])
            cols[2].metric("Ошибки", s["errors"])
            cols[3].metric("Аннотировано", annotated)
            cols[4].metric("Обосновано %", grounded_pct)
            cols[5].metric("Ср. полнота", avg_comp)
            cols[6].metric("Ср. полезность", avg_use)

            with st.expander("Результаты по запросам"):
                for q in queries:
                    label = f"{q['id']} \u2014 {q['category']}"
                    with st.expander(label):
                        st.markdown(f"**Запрос:** {q['query']}")
                        expected = ", ".join(q["expected_source_ids"])
                        st.markdown(f"**Ожидаемые источники:** `{expected}`")
                        if q["error"]:
                            st.error(q["error"])
                        else:
                            st.markdown("**Ответ:**")
                            st.markdown(q["answer"])
                            if q["source_count"] > 0:
                                sources_df = pd.DataFrame(
                                    sorted(q["sources"], key=lambda x: x["rank"])
                                )
                                st.markdown("**Источники:**")
                                st.dataframe(
                                    sources_df[["rank", "title", "url", "chunk_id"]],
                                    width="stretch",
                                )
                        ann = q["annotation"]
                        st.markdown("**Аннотации:**")
                        grounded_text = (
                            "Да" if ann["grounded"] is True
                            else ("Нет" if ann["grounded"] is False else "\u2014")
                        )
                        st.markdown(f"- Обоснованность: {grounded_text}")
                        comp_text = (
                            f"{ann['completeness']}/5"
                            if ann["completeness"] is not None else "\u2014"
                        )
                        st.markdown(f"- Полнота: {comp_text}")
                        use_text = (
                            f"{ann['usefulness']}/5"
                            if ann["usefulness"] is not None else "\u2014"
                        )
                        st.markdown(f"- Полезность: {use_text}")
                        if ann["notes"]:
                            st.markdown(f"- Заметки: {ann['notes']}")

        st.markdown("### Сводный балл качества")
        report = load_answer_eval_report(selected_kb_id)
        expert = compute_expert_score(report)
        user_diag = qd_compute_user_score(selected_kb_id)
        llm_eval_diag = compute_llm_eval_component(selected_kb_id)
        composite = compute_composite_score(expert, llm_eval_diag, user_diag)

        if composite["available"]:
            st.metric("Сводный балл", f"{composite['score']:.0%}")
            st.caption(
                f"Рассчитано по доступным компонентам: "
                f"{composite['filled_weight']:.0%} от полной методики."
            )
        else:
            st.info("Недостаточно данных для расчёта сводного балла.")

        diag_cols = st.columns(3)
        for col, comp_key, label, weight in [
            (diag_cols[0], "expert", "Экспертная оценка", "50%"),
            (diag_cols[1], "llm_eval", "Автоматическая оценка", "30%"),
            (diag_cols[2], "user", "Пользовательская оценка", "20%"),
        ]:
            c = composite["components"].get(comp_key)
            value = (
                f"{c['score']:.0%}"
                if (c and c.get("available") and c.get("score") is not None)
                else "\u2014"
            )
            col.metric(f"{label} ({weight})", value)

        with st.expander("Формула и методология"):
            st.markdown(
                "**Базовая формула:**\n\n"
                "0,5 \u00d7 экспертная оценка + 0,3 \u00d7 автоматическая оценка "
                "+ 0,2 \u00d7 пользовательская оценка\n\n"
                "Если часть компонентов отсутствует, веса доступных "
                "компонентов нормируются. Система не подставляет "
                "фиктивные значения за отсутствующие оценки.\n\n"
                "**Экспертная оценка** \u2014 среднее по ручным аннотациям "
                "(обоснованность, полнота, полезность) из "
                "answer_eval_results.json.\n\n"
                "**Автоматическая оценка** \u2014 среднее по автоматическим LLM-оценкам "
                "(обоснованность, полнота, полезность, качество цитирования, "
                "риск галлюцинации) из data/llm_eval.\n\n"
                "**Пользовательская оценка** \u2014 доля положительных оценок "
                "из feedback.jsonl."
            )

        st.markdown("### Экспорт данных")
        from src.export_data import (
            export_feedback,
            export_history,
            export_leaderboard,
            export_llm_evals,
        )

        with st.container():
            st.caption("Лидерборд (все базы знаний)")
            c1, c2, c3 = st.columns(3)
            c1.download_button("CSV", export_leaderboard("csv"), "leaderboard.csv", key="lb_csv")
            c2.download_button("JSON", export_leaderboard("json"), "leaderboard.json", key="lb_json")
            c3.download_button("XLSX", export_leaderboard("xlsx"), "leaderboard.xlsx", key="lb_xlsx")

        with st.container():
            st.caption(f"История запросов ({selected_kb_id})")
            c1, c2, c3 = st.columns(3)
            c1.download_button("CSV", export_history(selected_kb_id, "csv"), f"history_{selected_kb_id}.csv", key="hist_csv")
            c2.download_button("JSON", export_history(selected_kb_id, "json"), f"history_{selected_kb_id}.json", key="hist_json")
            c3.download_button("XLSX", export_history(selected_kb_id, "xlsx"), f"history_{selected_kb_id}.xlsx", key="hist_xlsx")

        with st.container():
            st.caption(f"Оценки пользователей ({selected_kb_id})")
            c1, c2, c3 = st.columns(3)
            c1.download_button("CSV", export_feedback(selected_kb_id, "csv"), f"feedback_{selected_kb_id}.csv", key="fb_csv")
            c2.download_button("JSON", export_feedback(selected_kb_id, "json"), f"feedback_{selected_kb_id}.json", key="fb_json")
            c3.download_button("XLSX", export_feedback(selected_kb_id, "xlsx"), f"feedback_{selected_kb_id}.xlsx", key="fb_xlsx")

        with st.container():
            st.caption(f"LLM-оценки ({selected_kb_id})")
            c1, c2, c3 = st.columns(3)
            c1.download_button("CSV", export_llm_evals(selected_kb_id, "csv"), f"llm_evals_{selected_kb_id}.csv", key="llm_csv")
            c2.download_button("JSON", export_llm_evals(selected_kb_id, "json"), f"llm_evals_{selected_kb_id}.json", key="llm_json")
            c3.download_button("XLSX", export_llm_evals(selected_kb_id, "xlsx"), f"llm_evals_{selected_kb_id}.xlsx", key="llm_xlsx")


def _fmt_score(result: dict) -> str:
    for key in ["reranker_score", "rrf_score", "similarity", "score", "distance"]:
        if key in result and result[key] is not None:
            value = result[key]
            if isinstance(value, (int, float)):
                return f"{key}: {value:.4f}"
            return f"{key}: {value}"
    return "—"


if is_admin():
    tab_analytics, tab_query, tab_kb, tab_eval = st.tabs(
        ["Аналитика", "Аналитический запрос", "Базы знаний", "Оценка"]
    )
else:
    tab_query = st.tabs(["Аналитический запрос"])[0]

if is_admin():
    with tab_analytics:
        _render_analytics_tab()

with tab_query:
    st.header("Аналитический запрос")
    st.caption(
        "Выберите режим анализа и задайте вопрос по текущей базе знаний."
    )

    if "query_profile" in st.session_state:
        st.session_state["query_profile"] = normalize_profile_id(
            st.session_state["query_profile"]
        )

    profiles = list_profiles()
    profile_id = st.selectbox(
        "Режим анализа",
        options=[p["id"] for p in profiles],
        format_func=lambda pid: get_profile(pid)["label"],
        key="query_profile",
    )
    profile = get_profile(profile_id)
    st.caption(profile["description"])

    question = st.text_area(
        "Ваш вопрос:",
        height=100,
        placeholder="Введите вопрос ...",
        key="query_question",
    )

    top_k, candidate_k = _render_retrieval_settings("query", profile_id=profile_id)

    if st.button("Получить ответ", type="primary", key="query_submit"):
        if not question.strip():
            st.warning("Введите вопрос.")
            st.stop()

        with st.spinner("Подбираю информацию..."):
            t0 = time.time()
            try:
                result = answer_question(
                    question=question.strip(),
                    top_k=top_k,
                    candidate_k=candidate_k,
                    include_context=True,
                    kb_id=selected_kb_id,
                    llm_policy=selected_kb.get("llm_policy"),
                    analysis_profile=profile_id,
                )
            except PolicyBlockedError as e:
                st.error(str(e))
                st.stop()
            except Exception as e:
                st.error(_user_friendly_error(e))
                st.stop()

        try:
            question_text = question.strip()
            context_text = result.get("context") or ""
            answer_text = result.get("answer") or ""
            sources_list = result.get("sources") or []
            estimated_context_tokens = max(1, round(len(context_text) / 4)) if context_text else 0
            estimated_output_tokens = max(1, round(len(answer_text) / 4)) if answer_text else 0
            estimated_input_tokens = max(1, round((len(question_text) + len(context_text)) / 4))
            total_ms = int((time.time() - t0) * 1000)

            interaction_id = save_interaction(
                kb_id=selected_kb_id,
                question=question_text,
                answer=answer_text,
                sources=sources_list,
                metadata={
                    "analysis_profile": profile_id,
                    "llm_provider": str(selected_kb.get("llm_policy", "")),
                    "retrieval_mode": "rerank",
                    "rerank_enabled": True,
                    "top_k": top_k,
                    "candidate_k": candidate_k,
                    "provider": result.get("provider"),
                    "model": result.get("model"),
                    "duration_ms": total_ms,
                    "total_ms": total_ms,
                    "retrieval_ms": result.get("retrieval_ms"),
                    "generation_ms": result.get("generation_ms"),
                    "estimated_input_tokens": estimated_input_tokens,
                    "estimated_output_tokens": estimated_output_tokens,
                    "estimated_context_tokens": estimated_context_tokens,
                    "retrieved_chunks_count": len(sources_list),
                    "used_sources_count": len(_group_sources(sources_list)),
                    "fallback_used": result.get("fallback_used", False),
                    "fallback_from": result.get("fallback_from"),
                    "fallback_reason": result.get("fallback_reason"),
                    "slow_threshold": SLOW_REQUEST_THRESHOLDS.get(top_k, 35000),
                    "is_slow": total_ms > SLOW_REQUEST_THRESHOLDS.get(top_k, 35000),
                },
            )
            st.session_state["current_interaction_id"] = interaction_id
            st.session_state["last_question"] = question.strip()
            st.session_state["last_answer"] = result["answer"]
            st.session_state["last_context"] = result.get("context")
            st.session_state["last_sources"] = result.get("sources")
        except Exception:
            st.warning("Не удалось сохранить историю запроса")

    if st.session_state.get("last_answer"):
        st.subheader("Ответ")
        st.markdown(_clean_answer_markdown(st.session_state["last_answer"]))

        st.divider()
        grouped_sources = _group_sources(st.session_state["last_sources"] or [])
        if not grouped_sources:
            st.info("Источники не найдены.")
        else:
            with st.expander("Источники", expanded=len(grouped_sources) == 1):
                _render_grouped_sources(grouped_sources, key_prefix="query")
            total_chunks = sum(len(s["chunk_ids"]) for s in grouped_sources)
            st.caption(
                f"Использовано источников: {len(grouped_sources)} · "
                f"фрагментов: {total_chunks}"
            )

        st.divider()
        current_id = st.session_state.get("current_interaction_id")
        if current_id:
            fb_key = f"feedback_submitted_{current_id}"
            if not st.session_state.get(fb_key, False):
                st.caption("Оцените ответ:")
                c1, c2 = st.columns(2)
                if c1.button("Полезный ответ", key=f"fb_up_{current_id}"):
                    save_feedback(current_id, 1, kb_id=selected_kb_id)
                    st.session_state[fb_key] = True
                    st.rerun()
                if c2.button("Ответ не помог", key=f"fb_down_{current_id}"):
                    st.session_state[f"fb_comment_{current_id}"] = True
                if st.session_state.get(f"fb_comment_{current_id}", False):
                    comment = st.text_area(
                        "Комментарий к ответу (необязательно)",
                        key=f"fb_text_{current_id}",
                    )
                    if st.button("Отправить оценку", key=f"fb_send_{current_id}"):
                        save_feedback(current_id, -1, comment, kb_id=selected_kb_id)
                        st.session_state[fb_key] = True
                        st.rerun()
            else:
                st.success("Спасибо за оценку!")

        st.divider()
        st.caption("Автоматическая оценка ответа:")
        current_id = st.session_state.get("current_interaction_id")
        if current_id:
            existing_eval = get_llm_eval_for_interaction(current_id, selected_kb_id)
            if existing_eval:
                ev = existing_eval.get("evaluation", {})
                if ev.get("score") is not None:
                    st.metric("Оценка качества", f"{ev['score']:.0%}")
                if ev.get("error"):
                    st.warning(f"Ошибка оценки: {ev['error']}")
                else:
                    with st.expander("Детали оценки"):
                        st.json(ev)
            else:
                eval_key = f"llm_eval_done_{current_id}"
                if not st.session_state.get(eval_key, False):
                    last_q = st.session_state.get("last_question")
                    last_a = st.session_state.get("last_answer")
                    if last_q and last_a:
                        if st.button(
                            "Оценить ответ автоматически",
                            key=f"llm_eval_btn_{current_id}",
                        ):
                            with st.spinner("Оценка ответа с помощью LLM..."):
                                try:
                                    eval_result = evaluate_answer(
                                        question=last_q,
                                        answer=last_a,
                                        context=st.session_state.get("last_context"),
                                        sources=st.session_state.get("last_sources"),
                                        llm_policy=selected_kb.get("llm_policy"),
                                    )
                                    save_llm_eval(
                                        selected_kb_id, current_id, eval_result,
                                    )
                                    st.session_state[eval_key] = True
                                    st.rerun()
                                except Exception as e:
                                    st.error(_user_friendly_error(e))

        st.divider()
        st.subheader("История запросов")

        history = load_history(selected_kb_id, limit=100)
        if not history:
            st.info("История запросов пока пуста.\n\nОтправьте первый запрос, чтобы начать её формирование.")
        else:
            feedback_map = _build_feedback_map(selected_kb_id)

            durations = [
                h.get("metadata", {}).get("duration_ms")
                for h in history
                if h.get("metadata", {}).get("duration_ms") is not None
            ]
            input_tokens = [
                h.get("metadata", {}).get("estimated_input_tokens")
                for h in history
                if h.get("metadata", {}).get("estimated_input_tokens") is not None
            ]
            positive_count = sum(
                1 for h in history
                if feedback_map.get(h["id"], {}).get("rating") == 1
            )

            avg_duration = int(sum(durations) / len(durations)) if durations else None
            avg_tokens = int(sum(input_tokens) / len(input_tokens)) if input_tokens else None

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Всего запросов", len(history))
            c2.metric("Среднее время ответа", _format_duration(avg_duration))
            c3.metric("Средние входные токены", _format_number(avg_tokens) if avg_tokens is not None else "\u2014")
            c4.metric("Положительных оценок", positive_count)

            search_text = st.text_input("Поиск", placeholder="Текст запроса", key="history_search")
            feedback_filter = st.selectbox(
                "Оценка",
                ["Все", "Положительные", "Отрицательные", "Без оценки"],
                key="history_feedback_filter",
            )

            filtered = []
            for h_item in history:
                fb = feedback_map.get(h_item["id"])
                rating = fb.get("rating") if fb else None

                if feedback_filter == "Положительные" and rating != 1:
                    continue
                if feedback_filter == "Отрицательные" and rating != -1:
                    continue
                if feedback_filter == "Без оценки" and rating is not None:
                    continue

                if search_text:
                    q = h_item.get("question", "").lower()
                    if search_text.lower() not in q:
                        continue

                filtered.append(h_item)

            for h_item in filtered:
                fb = feedback_map.get(h_item["id"])
                rating = fb.get("rating") if fb else None
                meta = h_item.get("metadata", {}) or {}
                duration = meta.get("duration_ms")
                tokens = meta.get("estimated_input_tokens")
                created = h_item.get("created_at", "")[:16]
                question_preview = h_item.get("question", "")[:55]

                label_parts = [created, _get_feedback_label(rating), question_preview]
                if duration is not None:
                    label_parts.append(_format_duration(duration))

                label = " | ".join(label_parts)

                with st.expander(label):
                    st.markdown("**Вопрос:**")
                    st.markdown(h_item.get("question", ""))
                    st.markdown("**Ответ:**")
                    st.markdown(h_item.get("answer", ""))

                    sources = h_item.get("sources") or []
                    if sources:
                        st.markdown("**Источники:**")
                        grouped = _group_sources(sources)
                        _render_grouped_sources(grouped, key_prefix=f"hist_{h_item['id'][:8]}")

                    st.markdown("**Параметры выполнения:**")
                    cols = st.columns(2)
                    with cols[0]:
                        st.markdown(f"Провайдер: {meta.get('provider', '\u2014')}")
                        _raw_pid = meta.get("analysis_profile")
                        _prof_label = get_profile(_raw_pid)["label"] if _raw_pid else "\u2014"
                        st.markdown(f"Профиль анализа: {_prof_label}")
                        st.markdown(f"Извлекаемые фрагменты: {meta.get('top_k', '\u2014')}")
                    with cols[1]:
                        st.markdown(f"Модель: {meta.get('model', '\u2014')}")
                        st.markdown(f"Режим поиска: {meta.get('retrieval_mode', '\u2014')}")
                        st.markdown(f"Ширина поиска: {meta.get('candidate_k', '\u2014')}")

                    has_timing = any(k in meta for k in ("duration_ms", "retrieval_ms", "generation_ms"))
                    has_tokens = any(k in meta for k in ("estimated_input_tokens", "estimated_output_tokens", "estimated_context_tokens"))
                    if has_timing or has_tokens:
                        st.markdown("**Время и токены:**")
                        tcols = st.columns(2)
                        with tcols[0]:
                            if meta.get("duration_ms") is not None:
                                st.markdown(f"Время ответа: {_format_duration(meta['duration_ms'])}")
                            if meta.get("retrieval_ms") is not None:
                                st.markdown(f"Время поиска: {_format_duration(meta['retrieval_ms'])}")
                            if meta.get("generation_ms") is not None:
                                st.markdown(f"Время генерации: {_format_duration(meta['generation_ms'])}")
                            if meta.get("estimated_input_tokens") is not None:
                                st.markdown(f"Входные токены: {_format_number(meta['estimated_input_tokens'])}")
                            if meta.get("estimated_output_tokens") is not None:
                                st.markdown(f"Выходные токены: {_format_number(meta['estimated_output_tokens'])}")
                        with tcols[1]:
                            if meta.get("estimated_context_tokens") is not None:
                                st.markdown(f"Токены контекста: {_format_number(meta['estimated_context_tokens'])}")
                            if meta.get("retrieved_chunks_count") is not None:
                                st.markdown(f"Найдено чанков: {meta['retrieved_chunks_count']}")
                            if meta.get("used_sources_count") is not None:
                                st.markdown(f"Использовано источников: {meta['used_sources_count']}")

                    if fb:
                        rating_label = _get_feedback_label(fb.get("rating"))
                        comment = fb.get("comment", "")
                        st.markdown(f"**Оценка пользователя:** {rating_label}")
                        if comment:
                            st.markdown(f"Комментарий: {comment}")


if is_admin():
    with tab_kb:
        _render_kb_management_tab()


if is_admin():
    with tab_eval:
        _render_eval_tab()

