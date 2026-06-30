from src.hybrid_retrieve import rrf_merge
from src.retrievers.bm25 import retrieve_bm25
from src.retrievers.common import build_context, build_result
from src.retrievers.dense import retrieve_dense


def retrieve_hybrid(
    kb_id: str | None,
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
) -> dict:
    dense_result = retrieve_dense(kb_id, query, top_k=candidate_k, candidate_k=candidate_k)
    bm25_result = retrieve_bm25(kb_id, query, top_k=candidate_k, candidate_k=candidate_k)
    merged = rrf_merge(
        dense_result["chunks"],
        bm25_result["chunks"],
        top_k=top_k,
    )
    context = build_context(merged)
    return build_result(merged, context, "hybrid", kb_id, top_k, candidate_k)
