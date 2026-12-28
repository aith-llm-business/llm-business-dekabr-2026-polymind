"""Ядро поиска по базе знаний «Витрина» (компонент сборки контекста, чекпоинт 2).

Публичный API:
  search_kb(query, top_k) -> list[RetrievedChunk]   — детерминированный поиск
  search_kb_multi(variants, limit)                  — multi-query агрегация
  load_chunks() -> list[Chunk]                      — нарезка базы (см. data/kb/README.md)
  build_tool_schema()                               — JSON-схема инструмента для агента
  format_context(chunks)                            — выдача в виде контекста для LLM
"""

from retrieval.embedder import EmbedderClient, EmbedderError
from retrieval.kb_search import Chunk, format_context, load_chunks, search_kb, search_kb_multi
from retrieval.schemas import DEFAULT_TOP_K, MAX_TOP_K, RetrievedChunk, SearchKBRequest
from retrieval.tool_schema import build_tool_schema

__all__ = [
    "DEFAULT_TOP_K",
    "MAX_TOP_K",
    "Chunk",
    "EmbedderClient",
    "EmbedderError",
    "RetrievedChunk",
    "SearchKBRequest",
    "build_tool_schema",
    "format_context",
    "load_chunks",
    "search_kb",
    "search_kb_multi",
]
