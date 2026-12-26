"""Общие утилиты узлов графа: доступ к хранилищу и журналу.

Хранилище (Store) живёт в contextvar: движок запуска назначает его на время
запуска тикета, узлы и инструменты читают текущее значение. Это позволяет не
таскать не-сериализуемые объекты через configurable чекпойнтера.
"""

import logging
from contextvars import ContextVar
from typing import Any

from db.store import Store

logger = logging.getLogger("agents")

_store_var: ContextVar[Store | None] = ContextVar("store", default=None)


def set_store(store: Store) -> object:
    """Назначает хранилище текущему контексту выполнения (движок запуска)."""
    return _store_var.set(store)


def reset_store(token: object) -> None:
    _store_var.reset(token)  # type: ignore[arg-type]


def get_store() -> Store:
    store = _store_var.get()
    if store is None:
        raise RuntimeError("Store не назначен: движок должен вызвать set_store перед запуском графа")
    return store


def message_tokens(raw: Any) -> tuple[int | None, int | None]:
    """Достаёт (input_tokens, output_tokens) из AIMessage.usage_metadata.

    Принимает сам AIMessage; None и не-сообщения дают (None, None) — у
    заглушек токенов нет.
    """
    if raw is None or isinstance(raw, (str, dict)):
        return None, None
    usage = getattr(raw, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    return (
        int(input_tokens) if input_tokens is not None else None,
        int(output_tokens) if output_tokens is not None else None,
    )
