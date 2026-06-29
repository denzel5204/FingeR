import argparse
import logging
import sys
import time

from src.bm25_retrieve import load_chunks, build_index, search as bm25_search
from src.config import DATA_PROCESSED_DIR, MAX_CONTEXT_CHARS, kb_processed_dir
from src.knowledge_base import load_knowledge_base, resolve_knowledge_base_path
from src.hybrid_retrieve import rrf_merge
from src.llm import generate_completion, resolve_llm_config, llm_transport_kwargs
from src.rerank_retrieve import load_reranker, rerank
from src.retrieve import get_collection, load_model, search as dense_search, normalize_dense_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.jsonl"

_PARSER: argparse.ArgumentParser | None = None

SYSTEM_PROMPT = (
    "Ты — ассистент Банка России. Отвечай на русском языке строго "
    "по предоставленным документам из контекста.\n\n"
    "Правила:\n"
    "1. Используй только информацию из контекста. "
    "Не используй внешние знания, не додумывай и не предполагай "
    "отсутствующие факты.\n"
    "2. Не пересказывай контекст дословно — переформулируй своими словами.\n"
    "3. Если контекст не содержит достаточной информации для полного ответа, "
    "напиши: «В предоставленных документах недостаточно информации "
    "для ответа на этот вопрос.» Не пытайся заполнить пробелы домыслами.\n"
    "4. Соблюдай финансовый и регуляторный стиль речи. "
    "Избегай общих фраз и воды.\n"
    "5. Отвечай только на поставленный вопрос. "
    "Не добавляй разделы и сведения, которые не помогают ответить на вопрос.\n"
    "6. Для коротких вопросов вида «что такое», «кто такой», "
    "«что означает», «дай определение» отвечай кратко: 1–3 абзаца "
    "или короткий список. Не добавляй отдельные разделы "
    "«Методы», «Источники», «Практическое значение», "
    "если пользователь их не просил.\n"
    "7. Используй подзаголовки только для сложных или аналитических "
    "вопросов. Если используешь подзаголовки, делай их простыми "
    "и прикладными: «Что это», «Основные функции», «Почему важно».\n"
    "8. Не повторяй одну и ту же мысль в разных формулировках.\n"
    "9. Если контекст содержит противоречивые данные, укажи на это "
    "и приведи разные версии из разных источников.\n"
    "10. Не начинай новый раздел, если не успеешь раскрыть "
    "и завершить его. Лучше дай меньше разделов, но полный ответ."
)


def build_context(results: list[dict], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    parts = []
    accumulated = 0

    for r in results:
        block = (
            f"Источник {r['rank']}: {r['title']}\n"
            f"URL: {r['url']}\n"
            f"Фрагмент: {r['chunk_id']}\n"
            f"{r['text']}\n"
        )
        if accumulated + len(block) > max_chars and parts:
            break
        parts.append(block)
        accumulated += len(block)

    return "\n".join(parts)


def generate_answer(
    question: str,
    context: str,
    provider_cfg: dict | None = None,
    analysis_profile: str | None = None,
) -> dict:
    from src.analysis_profiles import get_profile

    profile = get_profile(analysis_profile)

    if profile["max_tokens"] is not None:
        max_tokens = profile["max_tokens"]
    else:
        question_l = question.lower()
        is_detailed = any(
            marker in question_l
            for marker in ["подробно", "расскажи", "объясни", "проанализируй", "сравни"]
        )
        max_tokens = 2048 if is_detailed else 1024

    user_prompt = (
        "### Контекст\n"
        f"{context}\n\n"
        "### Вопрос\n"
        f"{question}\n\n"
        "### Инструкция\n"
        "Дай ответ на русском языке, используя только информацию из контекста.\n\n"
        "Рекомендации по форме:\n"
        "- Если вопрос простой или просит определение, дай короткий ответ "
        "без лишних разделов.\n"
        "- Для вопросов «что такое...» начни с определения в одном предложении, "
        "затем добавь не более 3–5 ключевых пунктов, если они есть в контексте.\n"
        "- Не добавляй разделы «Методы», «Источники», «Практическое значение» "
        "без необходимости.\n"
        "- Отвечай только на то, что спросил пользователь.\n"
        "- Если вопрос требует анализа, тогда используй подзаголовки и списки.\n"
        "- Для подробных вопросов — максимум 3 раздела.\n"
        "- Для подробного ответа используй структуру: "
        "1. Что это, 2. Основные задачи, 3. Как применяется.\n"
        "- Не добавляй раздел «Вывод» как отдельный заголовок, "
        "если ответ уже длинный.\n"
        "- В каждом разделе максимум 1 абзац или 3 пункта.\n"
        "- Весь ответ: 250–350 слов.\n"
        "- Никогда не начинай маркированный список, "
        "если не сможешь его завершить.\n"
        "- Не создавай разделы: "
        "«Выявляемые недобросовестные практики», "
        "«Направления применения», "
        "«Методы и источники информации» — "
        "если пользователь явно их не запросил.\n"
        "- Не перечисляй каждую деталь из контекста.\n"
        "- Если места не хватает, сокращай детали, а не добавляй новые разделы.\n"
        "- Если контекста слишком много, обобщи только самые важные факты.\n"
        "- Если вопрос просит перечисление, используй маркированный список.\n"
        "- Не добавляй пустые разделы.\n"
        "- Не пересказывай источник целиком.\n"
        "- Не повторяй одинаковую информацию.\n"
        "- Если информации в контексте недостаточно, прямо сообщи об этом.\n"
        "- Заверши ответ полностью. Не оставляй незаконченные списки "
        "или обрывки предложений.\n"
        "- Предпочти полный короткий ответ неполному длинному."
    )

    if profile["instruction"]:
        user_prompt += "\n\n" + profile["instruction"]

    answer = generate_completion(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        **llm_transport_kwargs(provider_cfg or {}),
    )
    return {"answer": answer}


def print_result(question: str, answer: str, sources: list[dict]) -> None:
    print(f"\nQuery: {question}")
    print(f"\nОтвет:\n{answer}\n")
    print("Источники:")
    for s in sources:
        print(f"  {s['rank']}. {s['title']}")
        print(f"     {s['url']}")
        print(f"     chunk: {s['chunk_id']}")
    print()


def retrieve_context(
    question: str,
    top_k: int = 5,
    candidate_k: int = 20,
    *,
    collection,
    model,
    bm25,
    bm25_chunks,
    reranker,
) -> dict:
    """Run Dense → BM25 → Hybrid RRF → Rerank → build_context.

    Returns {"context": str, "reranked": list[dict], "sources": list[dict]}.
    """
    logger.info("Retrieving context: %s (top_k=%d, candidate_k=%d)", question[:80], top_k, candidate_k)

    raw = dense_search(collection, model, question, candidate_k)
    dense_items = normalize_dense_results(raw)
    logger.info("Dense returned %d candidate(s)", len(dense_items))

    bm25_items = bm25_search(bm25, bm25_chunks, question, candidate_k)
    logger.info("BM25 returned %d candidate(s)", len(bm25_items))

    candidates = rrf_merge(
        dense_items, bm25_items,
        top_k=candidate_k,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0,
    )
    logger.info("Hybrid returned %d candidate(s)", len(candidates))

    reranked = rerank(question, candidates, top_k, reranker=reranker)
    logger.info("Reranked returned %d result(s)", len(reranked))

    context = build_context(reranked)
    logger.info("Context built (%d chars)", len(context))

    sources = [
        {
            "rank": r["rank"],
            "title": r["title"],
            "url": r["url"],
            "chunk_id": r["chunk_id"],
        }
        for r in reranked
    ]

    return {"context": context, "reranked": reranked, "sources": sources}


RETRY_SLEEPS = [5, 10, 20]


def _is_transient_error(e: Exception) -> bool:
    msg = str(e)
    transient = [
        "429", "503", "502", "504",
        "Too Many Requests", "Service Unavailable",
        "timeout", "timed out",
        "ConnectionError", "Connection refused",
    ]
    return any(p in msg for p in transient)


def answer_question(
    question: str,
    top_k: int = 5,
    candidate_k: int = 20,
    include_context: bool = False,
    *,
    collection,
    model,
    bm25,
    bm25_chunks,
    reranker,
    llm_policy: dict | None = None,
    analysis_profile: str | None = None,
) -> dict:
    logger.info("Answering: %s (top_k=%d, candidate_k=%d)", question[:80], top_k, candidate_k)

    provider_cfg = resolve_llm_config(llm_policy)

    ctx = retrieve_context(
        question, top_k, candidate_k,
        collection=collection, model=model,
        bm25=bm25, bm25_chunks=bm25_chunks, reranker=reranker,
    )

    last_error = None
    for attempt in range(1 + len(RETRY_SLEEPS)):
        if attempt > 0:
            wait = RETRY_SLEEPS[attempt - 1]
            logger.info(
                "Retry %d/%d after %ds ...",
                attempt + 1, 1 + len(RETRY_SLEEPS), wait,
            )
            time.sleep(wait)

        try:
            result = generate_answer(question, ctx["context"], provider_cfg=provider_cfg, analysis_profile=analysis_profile)
            ret = {
                "query": question,
                "answer": result["answer"],
                "sources": ctx["sources"],
                "reranked": ctx["reranked"],
            }
            if include_context:
                ret["context"] = ctx["context"]
            return ret
        except Exception as e:
            if _is_transient_error(e):
                last_error = e
                logger.warning(
                    "Transient error on answer_question (attempt %d): %s",
                    attempt + 1, e,
                )
            else:
                raise

    raise RuntimeError(
        f"Answer generation failed after {1 + len(RETRY_SLEEPS)} attempts: {last_error}"
    )


def parse_args() -> argparse.Namespace:
    global _PARSER
    parser = argparse.ArgumentParser(
        description="RAG answer generation over reranked Bank of Russia documents",
    )
    _PARSER = parser
    parser.add_argument("query", type=str, help="Search question")
    parser.add_argument("--top-k", type=int, default=5, help="Chunks for context (default: 5)")
    parser.add_argument("--candidate-k", type=int, default=20, help="Hybrid candidate pool (default: 20)")
    parser.add_argument("--show-context", action="store_true", help="Print context block before answer")
    parser.add_argument("--context-only", action="store_true", help="Print context and sources, skip generation (no API key needed)")
    parser.add_argument(
        "--kb",
        type=str,
        default=None,
        help="Knowledge base config name (e.g. 'demo')",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    query = args.query.strip()
    if not query:
        logger.error("Query is empty.")
        print("Usage: python -m src.rag_answer \"question\" [options]")
        sys.exit(1)

    logger.info("Query: %s", query)
    logger.info("Top-K: %d | Candidate-K: %d", args.top_k, args.candidate_k)

    try:
        kb_id = None
        chunks_path = CHUNKS_PATH
        if args.kb:
            try:
                kb_path = resolve_knowledge_base_path(kb_name=args.kb)
            except FileNotFoundError as exc:
                _PARSER.error(str(exc))
            kb = load_knowledge_base(kb_path)
            kb_id = kb["id"]
            chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"

        collection = get_collection(kb_id=kb_id)
        model = load_model()
        chunks = load_chunks(chunks_path)
        bm25, bm25_chunks = build_index(chunks)
        reranker = load_reranker()

        if args.context_only:
            ctx = retrieve_context(
                question=query,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                collection=collection,
                model=model,
                bm25=bm25,
                bm25_chunks=bm25_chunks,
                reranker=reranker,
            )
            context = ctx["context"]
            reranked = ctx["reranked"]

            print(f"\n--- Context ({len(reranked)} chunks, {len(context)} chars) ---")
            print(context)
            print("--- End context ---\n")
            print("Источники:")
            for r in reranked:
                print(f"  {r['rank']}. {r['title']}")
                print(f"     {r['url']}")
                print(f"     chunk: {r['chunk_id']}")
            print()
            logger.info("Done")
            return

        result = answer_question(
            question=query,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            include_context=args.show_context,
            collection=collection,
            model=model,
            bm25=bm25,
            bm25_chunks=bm25_chunks,
            reranker=reranker,
        )

        if args.show_context:
            print(f"\n--- Context ({len(result['reranked'])} chunks, {len(result['context'])} chars) ---")
            print(result["context"])
            print("--- End context ---\n")

        print_result(query, result["answer"], result["sources"])

    except Exception as e:
        logger.error(str(e))
        print(f"Error: {e}")
        sys.exit(1)

    logger.info("Done")


if __name__ == "__main__":
    main()
