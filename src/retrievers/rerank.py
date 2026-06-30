from src.retrievers.common import build_context, build_result
from src.retrievers.hybrid import retrieve_hybrid
from src.rerank_retrieve import load_reranker, rerank


def retrieve_rerank(
    kb_id: str | None,
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
) -> dict:
    hybrid_result = retrieve_hybrid(kb_id, query, top_k=candidate_k, candidate_k=candidate_k)
    reranker = load_reranker()
    results = rerank(query, hybrid_result["chunks"], top_k, reranker=reranker)
    context = build_context(results)
    return build_result(results, context, "rerank", kb_id, top_k, candidate_k)
