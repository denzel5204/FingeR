from src.retrievers.bm25 import retrieve_bm25
from src.retrievers.dense import retrieve_dense
from src.retrievers.hybrid import retrieve_hybrid
from src.retrievers.rerank import retrieve_rerank

_METHODS = {
    "dense": retrieve_dense,
    "bm25": retrieve_bm25,
    "hybrid": retrieve_hybrid,
    "rerank": retrieve_rerank,
}


def retrieve(
    kb_id: str | None,
    query: str,
    method: str = "hybrid",
    top_k: int = 5,
    candidate_k: int = 20,
) -> dict:
    fn = _METHODS.get(method)
    if fn is None:
        raise ValueError(
            f"Unknown retriever: {method!r}. "
            f"Available: {list(_METHODS)}"
        )
    return fn(kb_id, query, top_k=top_k, candidate_k=candidate_k)


def list_methods() -> list[str]:
    return list(_METHODS)


__all__ = [
    "retrieve",
    "list_methods",
]
