from src.retrievers.common import build_context, build_result
from src.retrieve import get_collection, load_model, search, normalize_dense_results


def retrieve_dense(
    kb_id: str | None,
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
) -> dict:
    collection = get_collection(kb_id=kb_id)
    model = load_model()
    raw = search(collection, model, query, top_k)
    items = normalize_dense_results(raw)
    context = build_context(items)
    return build_result(items, context, "dense", kb_id, top_k, top_k)
