"""JSON-схема инструмента search_kb для будущего агента (tool calling).

Единый источник правды — pydantic-модель SearchKBRequest: схема генерируется
из неё и коммитится рядом (src/retrieval/tool_schema.json). После правки
модели перегенерируйте файл: `make tool-schema` (или `python -m retrieval.cli
tool-schema --write`). Текст описания — это интерфейс модели: по нему она
решает, звать ли инструмент и как заполнить query, поэтому граница «что ищет /
что не ищет» прописана явно.
"""

from retrieval.schemas import DEFAULT_TOP_K, MAX_TOP_K, SearchKBRequest

TOOL_NAME = "search_kb"

TOOL_DESCRIPTION = (
    "Ищет по базе знаний правил магазина «Витрина»: доставка, возвраты, деньги, подписка, "
    "оплата, гарантия, пункты выдачи, бонусы, работа поддержки. Не подходит для статуса "
    "заказа, платежей и действий с заказом — для этого есть другие инструменты. Возвращает "
    "до top_k фрагментов правил с текстом и ссылкой на источник; если подходящих правил "
    "нет, возвращает пустой список."
)


def build_tool_schema() -> dict:
    """Собирает декларацию инструмента в формате OpenAI tool calling."""
    parameters = SearchKBRequest.model_json_schema()
    # Служебные поля pydantic в схеме для модели не нужны: title и docstring
    # модели дублируют описание инструмента на верхнем уровне.
    parameters.pop("title", None)
    parameters.pop("description", None)
    for prop in parameters.get("properties", {}).values():
        prop.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "parameters": parameters,
        },
    }


__all__ = ["TOOL_DESCRIPTION", "TOOL_NAME", "MAX_TOP_K", "DEFAULT_TOP_K", "build_tool_schema"]
