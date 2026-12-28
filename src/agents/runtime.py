"""Общие утилиты узлов графа: доступ к хранилищу и журналу.

Хранилище (Store) живёт в contextvar: движок запуска назначает его на время
запуска тикета, узлы и инструменты читают текущее значение. Это позволяет не
таскать не-сериализуемые объекты через configurable чекпойнтера.
"""

import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs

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


@dataclass
class LlmCall:
    """Один вызов модели: имя, время, токены; error — вызов упал."""

    model: str | None
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


@dataclass(eq=False)  # колбэки LangChain хранит в множестве: нужен hash по объекту
class LlmCallRecorder(BaseCallbackHandler):
    """Собирает все вызовы модели внутри узла: повторы, фолбэк и шаги
    агентного цикла. Без этого стоимость тикета считалась бы по последнему
    ответу и по имени основной модели."""

    calls: list[LlmCall] = field(default_factory=list)
    _started: dict[UUID, tuple[float, str | None]] = field(default_factory=dict)

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any) -> None:
        params = kwargs.get("invocation_params") or {}
        self._started[run_id] = (time.monotonic(), params.get("model") or params.get("model_name"))

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        message = getattr(response.generations[0][0], "message", None)
        input_tokens, output_tokens = message_tokens(message)
        self._finish(run_id, input_tokens=input_tokens, output_tokens=output_tokens)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, error=f"{type(error).__name__}: {error}"[:200])

    def _finish(self, run_id: UUID, **values: Any) -> None:
        started, model = self._started.pop(run_id, (time.monotonic(), None))
        self.calls.append(LlmCall(model=model, latency_ms=(time.monotonic() - started) * 1000, **values))


def with_recorder(config: RunnableConfig | None, recorder: LlmCallRecorder) -> RunnableConfig:
    """Конфиг вызова с подключённым сборщиком; исходный конфиг не меняется."""
    return merge_configs(config, {"callbacks": [recorder]})


def log_llm_call(
    ticket_id: str,
    *,
    node: str,
    role: str,
    cfg: AppConfig,
    valid: bool,
    recorder: LlmCallRecorder,
    agent_loop: bool = False,
    latency_ms: float | None = None,
    error: str | None = None,
    store: Store | None = None,
) -> None:
    """Журнал llm_calls (§16): строка на каждый вызов модели из recorder.

    valid — исход узла. В узле с одним контрактом он относится к последнему
    вызову, а предыдущие — отвергнутые попытки; в агентном цикле (agent_loop)
    — ко всем шагам. Если до модели дело не дошло, пишется одна строка со
    сбоем. Сбой записи журнала не валит тикет.
    """
    default_model = cfg.model_spec(role).model
    calls = recorder.calls or [LlmCall(model=None, latency_ms=latency_ms or 0.0)]
    try:
        target = store or get_store()
        for index, call in enumerate(calls):
            is_final = agent_loop or index == len(calls) - 1
            call_valid = valid and is_final and call.error is None
            target.log_llm_call(
                ticket_id=ticket_id,
                node=node,
                role=role,
                model=call.model or default_model,
                valid=call_valid,
                latency_ms=call.latency_ms,
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                error=None if call_valid else call.error or error or "ответ отвергнут, вызов повторён",
            )
    except Exception as exc:  # noqa: BLE001 — журнал не ломает обработку тикета
        logger.warning("llm_calls: запись не удалась (%s)", exc)
