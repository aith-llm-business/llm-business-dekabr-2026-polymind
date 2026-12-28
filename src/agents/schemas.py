"""Pydantic-модели мультиагентной системы (docs/architecture.md, разделы 3–11).

Каждый вызов модели — один валидируемый контракт: ClassifyOutput для
роутера, SpecialistResult для специалистов, ComposedResponse для композера,
EscalationPackage для эскалации, CuratorOutput для куратора. Вложенные
объекты состояния тикета — тоже Pydantic-модели (раздел 3).
"""

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

# --- Роутер (раздел 4) ---

Intent = Literal[
    "ORDER_STATUS",
    "ORDER_CANCEL",
    "ORDER_RETURN",
    "DELIVERY_ISSUE",
    "PAYMENT_REFUND",
    "SUBSCRIPTION_MANAGE",
    "PRODUCT_QUESTION",
    "POLICY_QUESTION",
    "OTHER",
]

# Перечень специалистов закрытый: ORDERS и PRODUCT_EXPERT — специалисты
# неденежной части; BILLING готовит денежную волну.
SpecialistName = Literal["ORDERS", "BILLING", "PRODUCT_EXPERT"]

TicketStatus = Literal[
    "ACTIVE",
    "WAITING_CLIENT",
    "WAITING_APPROVAL",
    "RESOLVED",
    "ESCALATED",
]


class IntentItem(BaseModel):
    intent: Intent
    entities: dict[str, str] = Field(default_factory=dict)  # например {"order_id": "12345"}
    brief: str  # что именно спросил клиент — задание специалисту


class Classification(BaseModel):
    intents: list[IntentItem] = Field(min_length=1)
    urgency: Literal["LOW", "MEDIUM", "HIGH"]
    sentiment: Literal["NEUTRAL", "NEGATIVE", "ANGRY"]


class ClassifyOutput(BaseModel):
    classification: Classification
    route: Literal["EXECUTE_PLAN", "ASK_CLIENT", "ESCALATE"]
    question: str | None = None  # обязателен при ASK_CLIENT
    reason: str


# --- План и волны (раздел 5) ---


class PlanItem(BaseModel):
    id: str  # "p1", "p2", …
    intent: IntentItem
    specialist: SpecialistName | None  # кто готовит основание; None — только денежная часть
    money: bool = False  # есть ли денежная часть
    status: Literal[
        "PENDING",
        "IN_PROGRESS",
        "RESOLVED",
        "PARTIAL",
        "NEEDS_CLARIFICATION",
        "FAILED",
        "WITHDRAWN",
        "ESCALATED",
    ]
    wave: int | None
    source: Literal["classify", "reroute"]
    reroutes: int = 0  # перенаправления MISROUTED; не более одного на пункт
    money_settled: bool = False  # денежная волна по пункту прошла; ставит decision_gate
    retries: int = 0


# --- Следующий шаг (вычисляет decision_gate, раздел 7) ---


class NextStep(BaseModel):
    action: Literal["wave", "billing", "composer", "escalation"]
    mode: Literal["FINAL", "QUESTION", "WAITING_APPROVAL"] | None = None
    reason: str
    # Причина эскалации для пакета (раздел 10); заполняет только decision_gate
    escalation_reason: (
        Literal[
            "ROUTER_DECISION",
            "SPECIALIST_FAILED",
            "POLICY_FORBIDDEN",
            "BUDGET_EXCEEDED",
            "INVALID_OUTPUT",
        ]
        | None
    ) = None


# --- Отчёты специалистов (раздел 6) ---


class ActionRecord(BaseModel):
    kind: str  # REFUND, CANCEL_SUBSCRIPTION, COMPENSATE_DELIVERY, …
    target_id: str
    amount: Decimal | None
    status: Literal[
        "PROPOSED",  # предложена агентом, решение за денежным контуром
        "DONE",  # исполнена (сразу в пределах лимита или после подтверждения)
        "AWAITING_APPROVAL",  # сверхлимитная, ждёт решения оператора
        "REJECTED_BY_OPERATOR",
        "SKIPPED",
    ]


class ClientPoint(BaseModel):
    text: str  # факт для ответа клиенту, без домыслов
    source: str  # идентификатор отчёта или документа базы знаний


class SpecialistReport(BaseModel):
    plan_item_id: str
    status: Literal["RESOLVED", "PARTIAL", "NEEDS_CLARIFICATION", "MISROUTED", "FAILED", "ESCALATE"]
    failure_kind: Literal["NOT_FOUND", "TOOL_ERROR", "POLICY_FORBIDDEN", "NEEDS_INFO", "OTHER"] | None
    clarification_question: str | None
    suggested_intent: IntentItem | None  # для MISROUTED
    new_intent: IntentItem | None  # заметил интент вне плана
    actions: list[ActionRecord]
    client_points: list[ClientPoint]
    policy_refs: list[str]


class SpecialistResult(BaseModel):
    reports: list[SpecialistReport]  # по одному на пункт задания


# --- Композер (раздел 9) ---


class ResponseSection(BaseModel):
    plan_item_id: str | None  # None — секция «вне компетенции» по интентам OTHER
    text: str


class ComposedResponse(BaseModel):
    mode: Literal["FINAL", "QUESTION", "WAITING_APPROVAL"]
    intro: str
    sections: list[ResponseSection]
    outro: str


# --- Эскалация (раздел 10) ---


class EscalationPackage(BaseModel):
    summary: str
    actions_done: list[ActionRecord]
    open_questions: list[str]
    client_notice: str  # короткое уведомление клиенту: что передано и что дальше, без сумм и дат
    reason: Literal[
        "ROUTER_DECISION",
        "SPECIALIST_FAILED",
        "POLICY_FORBIDDEN",
        "BUDGET_EXCEEDED",
        "INVALID_OUTPUT",
    ]
    urgency: Literal["LOW", "MEDIUM", "HIGH"]


# --- Оператор (разделы 12, 17) ---


class OperationEdit(BaseModel):
    """Правка одной операции в заявке: суммой можно только уменьшать."""

    kind: str
    target_id: str
    amount: Decimal


class OperatorDecision(BaseModel):
    """Решение оператора по заявке на подтверждение (раздел 12).

    Выход LLM-оператора: старший оператор читает заявку (операции, суммы,
    основания) и возвращает решение; запись в approval_decisions делает код
    драйвера, модель к таблицам доступа не имеет.
    """

    decision: Literal["APPROVE", "REJECT", "EDIT"]
    edited_operations: list[OperationEdit] = Field(default_factory=list)
    comment: str | None = None


# --- Куратор (раздел 11) ---


class CuratedFact(BaseModel):
    """Типизированный факт для долгосрочной памяти; source_ticket_id
    добавляет код узла, модель его не передаёт."""

    text: str
    category: Literal["PREFERENCE", "PROBLEM", "CONTEXT", "OTHER"]


class CuratorOutput(BaseModel):
    facts: list[CuratedFact]


# --- Контекст клиента (intake, разделы 2 и 11) ---


class ClientMessage(BaseModel):
    """Сообщение клиента в хронологии тикета."""

    text: str
    created_at: str = ""


class CustomerProfile(BaseModel):
    customer_id: str
    full_name: str
    email: str
    phone: str
    registered_at: str


class MemoryFact(BaseModel):
    text: str
    category: str = "OTHER"
    source_ticket_id: str


class RecentTicket(BaseModel):
    ticket_id: str
    outcome: str
    finished_at: str
    intents: list[str] = Field(default_factory=list)


class ClientContext(BaseModel):
    """Результат intake: профиль, факты из долгосрочной памяти, прошлые обращения."""

    profile: CustomerProfile | None = None
    memory_facts: list[MemoryFact] = Field(default_factory=list)
    recent_tickets: list[RecentTicket] = Field(default_factory=list)


class Counters(BaseModel):
    """Счётчики бюджета тикета (раздел 15)."""

    ask_client_rounds: int = 0  # общий с роутером и decision_gate
    classified_messages: int = 0  # сколько сообщений клиента уже классифицировано
