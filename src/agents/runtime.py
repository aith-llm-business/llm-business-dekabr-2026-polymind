"""Общие утилиты узлов графа: доступ к хранилищу и журналу.

Хранилище (Store) живёт в contextvar: движок запуска назначает его на время
запуска тикета, узлы и инструменты читают текущее значение. Это позволяет не
таскать не-сериализуемые объекты через configurable чекпойнтера.
"""

import logging
from contextvars import ContextVar
from typing import Any

from agents.config import AppConfig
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


def log_llm_call(
    ticket_id: str,
    *,
    node: str,
    role: str,
    cfg: AppConfig,
    valid: bool,
    latency_ms: float | None = None,
    raw: Any = None,
    error: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> None:
    """Строка журнала llm_calls: единый учёт вызовов LLM всех узлов (§16).

    Токены берутся из raw (usage_metadata), если не переданы явно; сбой
    записи журнал не должен валить тикет — предупреждение и продолжение.
    """
    if raw is not None and input_tokens is None and output_tokens is None:
        input_tokens, output_tokens = message_tokens(raw)
    try:
        get_store().log_llm_call(
            ticket_id=ticket_id,
            node=node,
            role=role,
            model=cfg.model_spec(role).model,
            valid=valid,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=error,
        )
    except Exception as exc:  # noqa: BLE001 — журнал не ломает обработку тикета
        logger.warning("llm_calls: запись не удалась (%s)", exc)
