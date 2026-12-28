"""Состояние тикета — единый контейнер TypedDict (раздел 3).

Редьюсеры (правила слияния параллельных записей) задаёт LangGraph:
параллельные ветки пишут только reports и собственный ключ сообщений —
оба с аппенд-редьюсерами. Остальные ключи пишут узлы, которые выполняются
по одному, поэтому редьюсера им не нужно. Общего ключа messages нет.
Любой новый ключ — только явным изменением схемы.
"""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from agents.schemas import (
    ClassifyOutput,
    ClientContext,
    ClientMessage,
    ComposedResponse,
    Counters,
    EscalationPackage,
    NextStep,
    PlanItem,
    SpecialistReport,
    TicketStatus,
)


class TicketState(TypedDict, total=False):
    ticket_id: str
    customer_id: str  # подставляет код из тикета, модель его не передаёт
    client_messages: Annotated[list[ClientMessage], operator.add]
    context: ClientContext | None  # результат intake
    classification: ClassifyOutput | None  # классификация и маршрут; при ASK_CLIENT — и текст вопроса
    plan: dict[str, PlanItem]  # ведёт только код
    wave_index: int
    reports: Annotated[list[SpecialistReport], operator.add]
    next_step: NextStep | None  # маршрут, вычисленный кодом узла
    counters: Counters
    pending_approval_id: str | None  # заявка в approval_requests, пока тикет на паузе
    status: TicketStatus  # ACTIVE | WAITING_CLIENT | WAITING_APPROVAL | RESOLVED | ESCALATED
    # История каждого специалиста — отдельный ключ: чужие сообщения не видны.
    orders_messages: Annotated[list[AnyMessage], add_messages]
    billing_messages: Annotated[list[AnyMessage], add_messages]
    product_expert_messages: Annotated[list[AnyMessage], add_messages]
    responses: Annotated[list[ComposedResponse], operator.add]
    escalation: EscalationPackage | None
