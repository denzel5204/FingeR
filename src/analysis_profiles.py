"""Analysis mode profiles — each profile defines a distinct analytical lens.

Every profile carries its own ``prompt`` template with ``{question}`` and
``{context}`` placeholders that the caller resolves at inference time.
"""


def _build_prompt(*, specific: str = "") -> str:
    parts = [
        "### Контекст\n{context}\n\n",
        "### Вопрос\n{question}\n\n",
        "### Инструкция\n",
        _BASE_INSTRUCTION,
    ]
    if specific:
        parts.extend(["\n\n", specific])
    return "".join(parts)


_BASE_INSTRUCTION = (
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

_RISK_INSTRUCTION = (
    "Дополнительные указания для анализа рисков:\n"
    "- Составь структурированный анализ рисков.\n"
    "- Используй разделы: Ключевой риск, Почему это важно, "
    "Наблюдаемые практики, Возможные последствия, Рекомендации.\n"
    "- Не добавляй раздел «Источники».\n"
    "- Объём: до 500 слов."
)

_CALCULATIONS_INSTRUCTION = (
    "Дополнительные указания для статистического анализа:\n"
    "- Если в контексте есть числовые данные, представь их в виде "
    "таблицы или списка ключевых показателей.\n"
    "- Опиши динамику и тенденции на основе цифр.\n"
    "- Если числовых данных нет, напиши общий аналитический ответ."
)

_EXECUTIVE_SUMMARY_INSTRUCTION = (
    "Дополнительные указания для краткого резюме:\n"
    "- Дай краткое резюме — не более 2–3 абзацев.\n"
    "- Выдели только самые важные факты.\n"
    "- Без подзаголовков, без списков."
)

_COMPLIANCE_INSTRUCTION = (
    "Дополнительные указания для комплаенс-анализа:\n"
    "- Оцени соответствие описанных практик требованиям регулятора.\n"
    "- Используй разделы: Нормативные требования, "
    "Оценка соблюдения, Возможные нарушения, Рекомендации.\n"
    "- Ссылайся на конкретные требования из контекста.\n"
    "- Объём: до 500 слов."
)

_VERSION_COMPARE_INSTRUCTION = (
    "Дополнительные указания для сравнения версий:\n"
    "- Выдели ключевые различия между документами или версиями.\n"
    "- Используй разделы: Текущая ситуация, Ключевые изменения, "
    "Прогноз и ожидания.\n"
    "- Если доступны данные за разные периоды, сравни их.\n"
    "- Объём: до 400 слов."
)

_CONFLICT_INSTRUCTION = (
    "Дополнительные указания для поиска противоречий:\n"
    "- Найди и явно укажи расхождения между разными "
    "источниками в контексте.\n"
    "- Используй разделы: Область расхождения, "
    "Позиция источника А, Позиция источника Б, Вывод.\n"
    "- Если противоречий нет, явно сообщи об этом.\n"
    "- Объём: до 400 слов."
)

_MANAGEMENT_BRIEF_INSTRUCTION = (
    "Дополнительные указания для управленческого резюме:\n"
    "- Подготовь краткий обзор для лица, принимающего решения.\n"
    "- Используй разделы: Ключевой вывод, Основные факты, "
    "Риски, Рекомендации.\n"
    "- Без длинных списков и технических деталей.\n"
    "- Объём: до 300 слов."
)

PROFILES = {
    "general": {
        "id": "general",
        "label": "Общий анализ",
        "description": (
            "Стандартный аналитический ответ без специализированной "
            "структуры. Подходит для большинства вопросов."
        ),
        "prompt": _build_prompt(),
        "max_tokens": None,
    },
    "risk": {
        "id": "risk",
        "label": "Оценка рисков",
        "description": (
            "Структурированный анализ рисков с выделением ключевых рисков, "
            "наблюдаемых практик, последствий и рекомендаций."
        ),
        "prompt": _build_prompt(specific=_RISK_INSTRUCTION),
        "max_tokens": 3072,
    },
    "calculations": {
        "id": "calculations",
        "label": "Расчёты и статистика",
        "description": (
            "Анализ с акцентом на числовые показатели, таблицы, "
            "динамику и тренды на основе количественных данных из контекста."
        ),
        "prompt": _build_prompt(specific=_CALCULATIONS_INSTRUCTION),
        "max_tokens": None,
    },
    "executive_summary": {
        "id": "executive_summary",
        "label": "Краткая сводка",
        "description": (
            "Максимально краткое резюме по вопросу — 2–3 абзаца, "
            "без подзаголовков и списков, только самое важное."
        ),
        "prompt": _build_prompt(specific=_EXECUTIVE_SUMMARY_INSTRUCTION),
        "max_tokens": 512,
    },
    "compliance": {
        "id": "compliance",
        "label": "Проверка соответствия",
        "description": (
            "Оценка соответствия требованиям регулирующих органов "
            "с выделением нормативных требований, обязательных процедур "
            "и потенциальных нарушений."
        ),
        "prompt": _build_prompt(specific=_COMPLIANCE_INSTRUCTION),
        "max_tokens": 3072,
    },
    "version_compare": {
        "id": "version_compare",
        "label": "Сравнение версий",
        "description": (
            "Выявление различий между версиями документов или "
            "изменений в регулировании за разные периоды."
        ),
        "prompt": _build_prompt(specific=_VERSION_COMPARE_INSTRUCTION),
        "max_tokens": 2048,
    },
    "conflict": {
        "id": "conflict",
        "label": "Поиск противоречий",
        "description": (
            "Выявление расхождений и противоречий между источниками, "
            "нормативными актами или официальными позициями "
            "в разных документах."
        ),
        "prompt": _build_prompt(specific=_CONFLICT_INSTRUCTION),
        "max_tokens": 2048,
    },
    "management_brief": {
        "id": "management_brief",
        "label": "Управленческое резюме",
        "description": (
            "Краткий аналитический обзор для принятия решений — "
            "ключевые выводы, риски и рекомендации в формате "
            "executive summary."
        ),
        "prompt": _build_prompt(specific=_MANAGEMENT_BRIEF_INSTRUCTION),
        "max_tokens": 1536,
    },
}

LEGACY_PROFILE_IDS = {
    "risk-analysis": "risk",
    "risk": "risk",
    "statistical": "calculations",
    "statistics": "calculations",
    "summary": "executive_summary",
    "short_summary": "executive_summary",
    "compliance-analysis": "compliance",
    "compliance": "compliance",
    "trend-analysis": "version_compare",
    "trend": "version_compare",
    "contradiction": "conflict",
    "conflict": "conflict",
    "executive-summary": "management_brief",
    "executive": "management_brief",
    "management_summary": "management_brief",
}


def normalize_profile_id(profile_id: str | None) -> str:
    if profile_id is None:
        return "general"
    if profile_id in PROFILES:
        return profile_id
    return LEGACY_PROFILE_IDS.get(profile_id, "general")


def get_profile(profile_id: str | None) -> dict:
    resolved = normalize_profile_id(profile_id)
    return PROFILES[resolved]


def list_profiles() -> list[dict]:
    return [
        PROFILES["general"],
        PROFILES["risk"],
        PROFILES["calculations"],
        PROFILES["executive_summary"],
        PROFILES["compliance"],
        PROFILES["version_compare"],
        PROFILES["conflict"],
        PROFILES["management_brief"],
    ]
