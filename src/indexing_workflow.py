import json
import logging
import time
from typing import Callable

from src.config import kb_processed_dir, kb_reports_dir
from src.embed import embed_kb
from src.ingest import ingest_kb

logger = logging.getLogger(__name__)


def get_chunk_count(kb_id: str) -> int:
    chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"
    if not chunks_path.exists():
        return 0
    count = 0
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def load_ingest_report(kb_id: str) -> dict | None:
    report_path = kb_reports_dir(kb_id) / "ingest_report.json"
    if not report_path.exists():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def run_pipeline(
    kb_id: str,
    ingest: bool = True,
    embed: bool = True,
    progress_callback: Callable[[dict], None] | None = None,
) -> dict:
    """Run the ingest → embed pipeline for a knowledge base.

    Args:
        kb_id: Knowledge base ID.
        ingest: Whether to run ingestion. If False, only embedding is run
                (requires existing chunks.jsonl).
        embed: Whether to run embedding after ingestion.
        progress_callback: Optional callback for progress updates;
                           receives dict with stage/progress/processed/total.

    Returns:
        Dict with pipeline results.
    """
    t_start = time.time()

    ingest_result = None
    embed_result = None
    pipeline_error = None

    # Step 1: ingest
    if ingest:
        logger.info("Starting ingest for KB: %s", kb_id)
        if progress_callback:
            progress_callback({
                "stage": "preparing", "stage_label": "Подготовка",
                "progress": 0.0, "processed": 0, "total": 0,
                "current_file": None, "message": "Запуск индексации",
            })
        try:
            ingest_result = ingest_kb(kb_id, progress_callback=progress_callback)
            logger.info("Ingest completed for KB: %s", kb_id)
        except RuntimeError as e:
            logger.error("Ingest failed for KB %s: %s", kb_id, e)
            ingest_result = {"status": "error", "error": str(e)}
            return _build_result(ingest_result, None, t_start, error=str(e))
        except Exception as e:
            logger.error("Ingest failed for KB %s: %s", kb_id, e)
            ingest_result = {"status": "error", "error": str(e)}
            return _build_result(ingest_result, None, t_start, error=str(e))
    else:
        ingest_result = {"status": "skipped"}

    # Step 2: embed
    if embed:
        total_chunks = get_chunk_count(kb_id)
        if total_chunks == 0:
            logger.warning("No chunks to embed for KB: %s", kb_id)
            embed_result = {"status": "skipped", "error": "No chunks found"}
            if progress_callback:
                progress_callback({
                    "stage": "done", "stage_label": "Завершено",
                    "progress": 1.0, "message": "Нет фрагментов для индексации",
                })
            return _build_result(ingest_result, embed_result, t_start)
        if progress_callback:
            progress_callback({
                "stage": "embed", "stage_label": "Создание эмбеддингов",
                "progress": 0.5, "processed": 0, "total": total_chunks,
                "current_file": None, "message": f"Загрузка модели эмбеддингов...",
            })
        try:
            embed_result = embed_kb(kb_id, progress_callback=progress_callback)
            logger.info("Embed completed for KB: %s", kb_id)
        except FileNotFoundError as e:
            logger.error("Embed failed for KB %s: %s", kb_id, e)
            embed_result = {"status": "error", "error": str(e)}
            return _build_result(ingest_result, embed_result, t_start, error=str(e))
        except Exception as e:
            logger.error("Embed failed for KB %s: %s", kb_id, e)
            embed_result = {"status": "error", "error": str(e)}
            return _build_result(ingest_result, embed_result, t_start, error=str(e))
    else:
        embed_result = {"status": "skipped"}

    if progress_callback:
        progress_callback({
            "stage": "done", "stage_label": "Завершено",
            "progress": 1.0, "message": "Индексация завершена",
        })

    return _build_result(ingest_result, embed_result, t_start, error=pipeline_error)


def _build_result(
    ingest_result: dict | None,
    embed_result: dict | None,
    t_start: float,
    error: str | None = None,
) -> dict:
    duration = time.time() - t_start
    total_chunks = 0
    processed_files = 0
    failed_files = 0
    unsupported_files = 0
    empty_documents = 0

    if ingest_result:
        total_chunks += ingest_result.get("total_chunks", 0)
        processed_files += ingest_result.get("processed_files", 0)
        failed_files += ingest_result.get("failed_files", 0)
        unsupported_files += ingest_result.get("unsupported_files", 0)
        empty_documents += ingest_result.get("empty_documents", 0)

    if error:
        overall_status = "error"
    elif embed_result and embed_result.get("status") == "error":
        overall_status = "error"
    elif ingest_result and ingest_result.get("status") in ("error",):
        overall_status = "error"
    elif ingest_result and embed_result:
        if ingest_result.get("status") in ("ok", "skipped") and embed_result.get("status") == "skipped":
            overall_status = "partial"
        else:
            overall_status = "ok"
    else:
        overall_status = "ok"

    return {
        "status": overall_status,
        "ingest": ingest_result,
        "embed": embed_result,
        "processed_files": processed_files,
        "failed_files": failed_files,
        "unsupported_files": unsupported_files,
        "empty_documents": empty_documents,
        "total_chunks": total_chunks,
        "duration_seconds": round(duration, 2),
        "error": error,
    }
