"""Типы ядра поиска и контракт инструмента search_kb.

SearchKBRequest — pydantic-модель аргументов будущего инструмента агента;
JSON-схема инструмента генерируется из неё (см. tool_schema.py), поэтому
валидация на стороне обёртки агента и схема для модели всегда совпадают.
"""

from pydantic import BaseModel, ConfigDict, Field

# Границы top_k повторяют ограничения из JSON-схемы инструмента:
# модель физически не может запросить больше 10 фрагментов. Дефолт 5: фрагменты
# корпуса короткие (1–3 предложения, в среднем ~37 токенов), 5 штук — это
# ~200–250 токенов контекста агента, а запас глубины страхует от лексического
# шума гибридного порядка (сильный фрагмент может стоять на 4–5 месте).
DEFAULT_TOP_K = 5
MAX_TOP_K = 10


class SearchKBRequest(BaseModel):
    """Аргументы инструмента search_kb.

    extra="forbid" даёт в JSON-схеме additionalProperties: false —
    модель не может добавить несуществующие поля вызова.
    """

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        description=(
            "Переформулированный вопрос о правилах магазина одним предложением, без имён, номеров заказа и сумм клиента"
        ),
    )
    top_k: int = Field(
        DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
        description="Сколько фрагментов вернуть",
    )


class RetrievedChunk(BaseModel):
    """Один фрагмент базы знаний в выдаче поиска.

    chunk_id — стабильный идентификатор из {#...}-якоря раздела статьи:
    по нему эталоны тестового набора сопоставляются с выдачей.
    """

    chunk_id: str
    text: str
    article_title: str
    heading: str
    source_file: str
    score: float
