"""Движок запуска тикетов: чекпойнтер, очередь сообщений тикета, исходы.

Правила одновременной работы (раздел 12):
- один тикет — один активный запуск: сообщение, пришедшее во время
  обработки или паузы, попадает в ticket_inbox и обрабатывается после
  завершения активного запуска; заявка на подтверждение от этого не
  отменяется;
- новый запуск графа начинается с intake и router (раздел 2): сообщение
  клиента — включая ответ на уточняющий вопрос — это новый запуск на той
  же ветке чекпойнтера (thread_id = ticket_id).
"""

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langgraph.types import Command

from agents.config import load_config
from agents.graph import build_graph
from agents.runtime import reset_store, set_store
from agents.schemas import ClientMessage, Counters
from agents.state import TicketState
from db.store import Store
from memory.checkpoint import open_checkpointer


@dataclass
class RunResult:
    """Итог одного запуска графа."""

    ticket_id: str
    status: str
    state: dict[str, Any]
    interrupts: list[Any] = field(default_factory=list)
    responses: list[str] = field(default_factory=list)

    @property
    def last_response(self) -> str | None:
        return self.responses[-1] if self.responses else None


class SupportEngine:
    """Владелец чекпойнтера и графа; вход для демо, тестов и eval."""

    def __init__(self, db_path: str | Path, ckpt_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.ckpt_path = Path(ckpt_path)
        self.store: Store | None = None
        self.graph = None
        self._saver_cm = None
        self._busy: set[str] = set()
        self._lock = asyncio.Lock()
        self._started_at: dict[str, float] = {}  # тикет → monotonic начала первого запуска
        self.cfg = load_config()

    async def __aenter__(self) -> "SupportEngine":
        self.store = Store(self.db_path)
        self._store_token = set_store(self.store)
        self._saver_cm = open_checkpointer(self.ckpt_path)
        self.saver = await self._saver_cm.__aenter__()
        self.graph = build_graph().compile(checkpointer=self.saver)
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self._saver_cm.__aexit__(*exc_info)
        reset_store(self._store_token)
        self.store.close()

    def _run_config(self, ticket_id: str, scenario: Any) -> dict:
        return {
            "configurable": {"thread_id": ticket_id, "stub_scenario": scenario},
            "recursion_limit": self.cfg.budgets.recursion_limit,
        }

    def _initial_state(self, ticket_id: str, customer_id: str, text: str) -> TicketState:
        return TicketState(
            ticket_id=ticket_id,
            customer_id=customer_id,
            client_messages=[ClientMessage(text=text)],
            plan={},
            wave_index=0,
            reports=[],
            counters=Counters(),
            responses=[],
            status="ACTIVE",
            pending_approval_id=None,
            next_step=None,
            classification=None,
            context=None,
            escalation=None,
            orders_messages=[],
            billing_messages=[],
            product_expert_messages=[],
        )

    async def start_ticket(
        self, customer_id: str, text: str, *, ticket_id: str | None = None, scenario: Any = None
    ) -> RunResult:
        """Новый тикет: отдельная ветка чекпойнтера, запуск с intake."""
        ticket_id = ticket_id or f"t-{uuid.uuid4().hex[:8]}"
        self._started_at.setdefault(ticket_id, time.monotonic())
        config = self._run_config(ticket_id, scenario)
        state = self._initial_state(ticket_id, customer_id, text)
        self._busy.add(ticket_id)
        try:
            return await self._invoke(ticket_id, state, config, scenario)
        finally:
            self._busy.discard(ticket_id)

    async def respond(self, ticket_id: str, text: str, *, scenario: Any = None) -> RunResult:
        """Новое сообщение клиента: в очередь, если тикет занят или на паузе
        (раздел 12); иначе новый запуск графа с intake и router."""
        async with self._lock:
            paused = await self._is_paused(ticket_id)
            if ticket_id in self._busy or paused:
                self.store.inbox_put(ticket_id, text)
                snapshot = await self.graph.aget_state(self._run_config(ticket_id, scenario))
                return RunResult(
                    ticket_id=ticket_id,
                    status=snapshot.values.get("status", "ACTIVE"),
                    state=dict(snapshot.values),
                    responses=[],
                )
            self._busy.add(ticket_id)
        try:
            config = self._run_config(ticket_id, scenario)
            update = {"client_messages": [ClientMessage(text=text)], "status": "ACTIVE"}
            return await self._invoke(ticket_id, update, config, scenario)
        finally:
            self._busy.discard(ticket_id)

    async def _is_paused(self, ticket_id: str) -> bool:
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": ticket_id}})
        return snapshot.next != ()

    async def _invoke(self, ticket_id: str, update: dict | TicketState, config: dict, scenario: Any) -> RunResult:
        """Запуск графа; движок сам не обслуживает interrupt — их возвращает
        RunResult (обслуживает заглушка-драйвер оператора, раздел 17)."""
        result = await self.graph.ainvoke(update, config=config)
        interrupts = []
        if isinstance(result, dict) and "__interrupt__" in result:
            interrupts = list(result["__interrupt__"])
        snapshot = await self.graph.aget_state(config)
        values = dict(snapshot.values)
        status = values.get("status", "ACTIVE")
        responses = [self._format_response(r) for r in values.get("responses", [])]
        direct = self._direct_message(values, status)
        if direct:
            responses.append(direct)
        self._record_outcome(ticket_id, values, status)
        # На паузе очередь не трогаем: сообщения дождутся решения оператора
        drained = [] if interrupts else self.store.inbox_drain(ticket_id)
        if drained:
            # Очередь сообщений тикета обрабатывается после завершения
            # активного запуска (раздел 12, правило 1).
            follow = {"client_messages": [ClientMessage(text=text) for text in drained], "status": "ACTIVE"}
            return await self._invoke(ticket_id, follow, config, scenario)
        return RunResult(
            ticket_id=ticket_id,
            status="INTERRUPTED" if interrupts else str(status),
            state=values,
            interrupts=[intr.value for intr in interrupts],
            responses=responses,
        )

    def _direct_message(self, values: dict, status: str) -> str | None:
        """Текст клиенту мимо композера: вопрос роутера или уведомление об
        эскалации (раздел 9)."""
        if status == "WAITING_CLIENT":
            classification = values.get("classification")
            return classification.question if classification and classification.route == "ASK_CLIENT" else None
        if status == "ESCALATED" and values.get("escalation"):
            return values["escalation"].client_notice
        return None

    def _format_response(self, response: Any) -> str:
        """ComposedResponse → текст для клиента (intro + секции + outro).

        Снимок из чекпойнтера возвращает dict, а не Pydantic-объекты —
        поддерживаем оба представления.
        """
        if response is None:
            return ""
        intro = response["intro"] if isinstance(response, dict) else response.intro
        outro = response["outro"] if isinstance(response, dict) else response.outro
        sections = response["sections"] if isinstance(response, dict) else response.sections
        parts = [intro]
        for section in sections:
            text = section["text"] if isinstance(section, dict) else section.text
            parts.append(text)
        parts.append(outro)
        return "\n".join(part for part in parts if part)

    def _record_outcome(self, ticket_id: str, values: dict, status: str) -> None:
        """Исход тикета в ticket_outcomes (раздел 16): точка для метрик."""
        if status in ("ACTIVE", "INTERRUPTED"):
            return
        intents: list[str] = []
        try:
            intents = self._intents_of(values.get("classification"))
        except Exception:  # noqa: BLE001 — журнал исхода не должен валить движок
            intents = []
        # Метрики §17: число вызовов и токены — из журнала (router_calls +
        # specialist_reports), время — от первого запуска тикета до исхода.
        model_calls, total_tokens = self.store.ticket_llm_stats(ticket_id)
        started = self._started_at.get(ticket_id)
        duration_ms = (time.monotonic() - started) * 1000 if started is not None else None
        if status in ("RESOLVED", "ESCALATED"):
            # Терминальный исход: жизненный цикл тикета замерен
            self._started_at.pop(ticket_id, None)
        self.store.record_outcome(
            ticket_id=ticket_id,
            customer_id=values.get("customer_id"),
            outcome=str(status),
            intents=intents,
            model_calls=model_calls,
            total_tokens=total_tokens,
            duration_ms=duration_ms,
        )

    def _intents_of(self, classification: Any) -> list[str]:
        """Интенты классификации; снимок из чекпойнтера возвращает dict,
        внутри запуска — Pydantic-объекты, поддерживаем оба представления."""
        if classification is None:
            return []
        if isinstance(classification, dict):
            items = (classification.get("classification") or {}).get("intents") or []
        else:
            items = classification.classification.intents or []
        return [str(item["intent"]) if isinstance(item, dict) else str(item.intent) for item in items]

    async def resume(self, ticket_id: str, *, scenario: Any = None) -> RunResult:
        """Возобновление после решения оператора: Command(resume) продолжает
        граф с узла money_pause (раздел 8)."""
        config = self._run_config(ticket_id, scenario)
        async with self._lock:
            self._busy.add(ticket_id)
        try:
            return await self._invoke(ticket_id, Command(resume={"resolved": True}), config, scenario)
        finally:
            self._busy.discard(ticket_id)
