"""Заглушки LLM для прогонов без реальных моделей.

Требование прогона: не один глобальный фейк с фиксированной строкой, а
заглушки, возвращающие валидные схемы (ClassifyOutput, отчёты специалистов,
секции композера) под каждый тестовый сценарий. Сценарий задаёт очереди
ответов по ролям; StubScenario.build_model(role) отдаёт модель-заглушку,
разделяющую очередь роли.

Для специалистов (create_agent) очередь raw расходуется в агентном цикле:
tool calls, затем финальный tool call с именем схемы (ToolStrategy — так
langchain собирает структурированный выход, когда модель не поддерживает
нативный). Для узлов с одним LLM-вызовом (router, composer, escalation,
curator) очередь structured расходуется по одному валидному объекту на вызов.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ConfigDict, Field


class StubScriptExhausted(RuntimeError):
    """Сценарий заглушки исчерпан: тест записал меньше ответов, чем вызовов."""


@dataclass
class RoleScript:
    """Очереди одной роли: сырые сообщения агентного цикла и структурные выходы."""

    raw: list[AIMessage] = field(default_factory=list)
    structured: list[BaseModel] = field(default_factory=list)


class StubScenario:
    """Пер-сценарная конфигурация заглушек: ключ → очередь ответов.

    Ключ — имя роли (router_classify, composer, curator, escalation), для
    специалистов — «specialist:ORDERS» и т.п. (обёртка кладёт имя специалиста
    в configurable[stub_role_key]). Сценарий передаётся в граф через
    configurable["stub_scenario"] и доходит до каждого вызова
    build_chat_model — включая узлы параллельных веток.
    """

    def __init__(self, scripts: dict[str, RoleScript] | None = None) -> None:
        self.scripts: dict[str, RoleScript] = scripts or {}

    def role_script(self, key: str) -> RoleScript:
        return self.scripts.setdefault(key, RoleScript())

    def build_model(self, key: str, model_name: str = "stub") -> "StubChatModel":
        return StubChatModel(model_name=model_name, script=self.role_script(key))

    def add_structured(self, role: str, item: BaseModel) -> None:
        self.role_script(role).structured.append(item)

    def add_raw(self, role: str, message: AIMessage) -> None:
        self.role_script(role).raw.append(message)


class StubChatModel(BaseChatModel):
    """Заглушка чат-модели: отдаёт записанные ответы по очереди.

    script хранится по ссылке (arbitrary type): клоны модели после bind_tools
    разделяют одну очередь. with_structured_output возвращает Runnable,
    отдающий записанный Pydantic-объект, валидируя его по схеме — тот же
    контракт, что у with_structured_output реальной модели.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "stub"
    script: RoleScript = Field(default_factory=RoleScript)

    @property
    def _llm_type(self) -> str:
        return "stub-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "StubChatModel":
        # Заглушка не привязывает инструменты: структура вызова задаётся сценарием.
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Sequence[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not self.script.raw:
            raise StubScriptExhausted("Сценарий заглушки исчерпан (raw): добавьте ответы в StubScenario")
        message = self.script.raw.pop(0)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(self, schema: type[BaseModel], *, include_raw: bool = False, **kwargs: Any) -> Runnable:
        return _StubStructured(schema=schema, script=self.script, include_raw=include_raw)


class _StubStructured(Runnable):
    """Structured-output обёртка заглушки: возвращает записанный объект.

    Контракт совпадает с реальной моделью: instance схемы или,
    при include_raw=True, dict с ключами raw (AIMessage с JSON-текстом) и
    parsed. with_retry/with_fallbacks навешиваются снаружи как на любой Runnable.
    """

    def __init__(self, schema: type[BaseModel], script: RoleScript, include_raw: bool) -> None:
        super().__init__()
        self.schema = schema
        self.script = script
        self.include_raw = include_raw

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        if not self.script.structured:
            raise StubScriptExhausted("Сценарий заглушки исчерпан (structured): добавьте ответы в StubScenario")
        item = self.script.structured.pop(0)
        if isinstance(item, self.schema):
            parsed = item
        else:
            parsed = self.schema.model_validate(item.model_dump())
        if self.include_raw:
            raw = AIMessage(content=json.dumps(json.loads(parsed.model_dump_json()), ensure_ascii=False))
            return {"raw": raw, "parsed": parsed}
        return parsed

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        # Заглушки синхронные и мгновенные; асинхронный контракт графа сохраняем.
        return self.invoke(input, config)


# ---------- Хелперы сценариев (тесты, демо, eval) ----------


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    """AIMessage с обычным tool call доменного инструмента."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def struct_tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    """AIMessage с tool call структурированного выхода (ToolStrategy)."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def scenario_of(**roles) -> StubScenario:
    """Сценарий заглушек: ключи ролей → списки структурных ответов или RoleScript."""
    scripts: dict[str, RoleScript] = {}
    for key, value in roles.items():
        if isinstance(value, RoleScript):
            scripts[key] = value
        else:
            scripts[key] = RoleScript(raw=[], structured=list(value))
    return StubScenario(scripts)
