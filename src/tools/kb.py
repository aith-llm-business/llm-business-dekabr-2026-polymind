"""Инструмент search_kb для ProductExpertAgent (раздел 6 и 11).

Тонкая обёртка над реализованным ядром поиска src/retrieval: валидация
аргументов той же Pydantic-моделью, из которой собрана tool-схема
(SearchKBRequest), вызов search_kb, выдача в формате контекста модели.
Ядро не переписывается и не дублируется. База знаний общая, фильтра по
владельцу не требует — контекст запуска инструменту не нужен.
"""

from langchain_core.tools import tool

from retrieval.kb_search import format_context
from retrieval.kb_search import search_kb as _search_kb
from retrieval.schemas import SearchKBRequest


@tool
def search_kb(query: str, top_k: int = 5) -> str:
    """Гибридный поиск по базе знаний «Витрина»: возвращает до top_k
    фрагментов правил с источниками. Пустая выдача — «информации в базе
    нет», это нормальный ответ инструмента."""
    request = SearchKBRequest(query=query, top_k=top_k)
    chunks = _search_kb(request.query, request.top_k)
    if not chunks:
        return "По базе знаний правил ничего не найдено."
    return format_context(chunks)


KB_TOOLS = [search_kb]
