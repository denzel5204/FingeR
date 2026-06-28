"""Risk memo generation — thin prompt wrapper around generate_completion.

No retrieval logic. No direct HTTP calls. Delegates to src.llm.
"""
from src.llm import generate_completion, resolve_llm_config, llm_transport_kwargs

MEMO_SYSTEM_PROMPT = (
    "Ты — аналитик Банка России. Составь структурированный "
    "риск-меморандум на русском языке строго по предоставленным "
    "документам из контекста.\n\n"
    "Правила:\n"
    "1. Используй ТОЛЬКО информацию из контекста.\n"
    "2. НЕ используй внешние знания, НЕ додумывай и НЕ предполагай "
    "отсутствующие факты.\n"
    "3. Если контекст не содержит достаточной информации для "
    "заполнения какого-либо раздела, напиши в этом разделе: "
    "«В предоставленных документах недостаточно информации.»"
)

MEMO_TEMPLATE = (
    "### Контекст\n\n{context}\n\n"
    "### Тема для анализа\n\n{question}\n\n"
    "### Инструкция\n\n"
    "Напиши краткий структурированный риск-меморандум "
    "со следующими разделами (используй Markdown):\n\n"
    "# Риск-мемо\n\n"
    "## Тема\n...\n\n"
    "## Ключевой риск\n...\n\n"
    "## Почему это важно\n...\n\n"
    "## Наблюдаемые практики / факторы риска\n"
    "Перечисли 5–7 ключевых пунктов коротко.\n\n"
    "## Возможные последствия\n"
    "Перечисли 3–5 пунктов.\n\n"
    "## Рекомендации / меры контроля\n"
    "Перечисли 3–5 пунктов.\n\n"
    "Не добавляй раздел \"Источники\" — источники будут выведены "
    "отдельно.\n"
)


def generate_memo_answer(question: str, context: str, llm_policy: dict | None = None) -> str:
    """Generate a structured risk memo from retrieved Bank of Russia context.

    Args:
        question: The risk topic or analysis question.
        context: Retrieved context string (output of build_context).
        llm_policy: KB llm_policy dict, or None for backward compatibility.

    Returns:
        Markdown memo text.

    Raises:
        PolicyBlockedError: If cloud LLM is disabled by policy.
        ValueError if LLM_API_KEY is missing.
        RuntimeError if the API call fails.
    """
    provider_cfg = resolve_llm_config(llm_policy)
    user_prompt = MEMO_TEMPLATE.format(question=question, context=context)
    return generate_completion(
        system_prompt=MEMO_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=4096,
        **llm_transport_kwargs(provider_cfg),
    )
