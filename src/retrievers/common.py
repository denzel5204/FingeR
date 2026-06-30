def deduplicate_sources(chunks: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for c in chunks:
        url = c.get("url", "")
        if url not in seen:
            title = c.get("title", "")
            seen[url] = {"title": title, "url": url, "chunk_ids": []}
        seen[url]["chunk_ids"].append(c["chunk_id"])
    return list(seen.values())


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(c.get("text", "") for c in chunks)


def build_result(
    chunks: list[dict],
    context: str,
    method: str,
    kb_id: str | None,
    top_k: int,
    candidate_k: int,
) -> dict:
    return {
        "context": context,
        "sources": deduplicate_sources(chunks),
        "chunks": chunks,
        "method": method,
        "kb_id": kb_id,
        "top_k": top_k,
        "candidate_k": candidate_k,
    }
