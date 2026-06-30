from src.bm25_retrieve import build_index, load_chunks, search as bm25_search
from src.config import DATA_PROCESSED_DIR, kb_processed_dir
from src.retrievers.common import build_context, build_result


def retrieve_bm25(
    kb_id: str | None,
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
) -> dict:
    if kb_id:
        chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"
    else:
        chunks_path = DATA_PROCESSED_DIR / "chunks.jsonl"
    chunks = load_chunks(chunks_path)
    bm25, bm25_chunks = build_index(chunks)
    items = bm25_search(bm25, bm25_chunks, query, top_k)
    context = build_context(items)
    return build_result(items, context, "bm25", kb_id, top_k, top_k)
