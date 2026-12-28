"""Пер-сценарные конфигурации заглушек LLM для демо и eval.

Каждый сценарий — это шаги диалога: текст клиента + StubScenario (очереди
ответов по ролям) + политика заглушки оператора для пауз. Идентификаторы
сущностей берутся из синтетической базы наprepare-шаге, поэтому сценарии
не зависят от конкретных номеров.
"""

import sqlite3
from dataclasses import dataclass, field

from agents.llm_stubs import RoleScript, StubScenario, scenario_of, struct_tool_call, tool_call  # noqa: F401 — общие хелперы
from agents.operator_stub import OperatorPolicy
from agents.schemas import (
    Classification,
    ClassifyOutput,
    ComposedResponse,
    CuratorOutput,
    EscalationPackage,
    IntentItem,
    OperatorDecision,
    ResponseSection,
)


def classify(
    route: str, intents: list[tuple[str, dict[str, str], str]], *, question: str | None = None
) -> ClassifyOutput:
    return ClassifyOutput(
        classification=Classification(
            intents=[IntentItem(intent=intent, entities=entities, brief=brief) for intent, entities, brief in intents],
            urgency="LOW",
            sentiment="NEUTRAL",
        ),
        route=route,  # type: ignore[arg-type]
        question=question,
        reason="демо-сценарий на заглушках",
    )


# ---------- Выборка сущностей из синтетической базы ----------


def find_delivered_order(conn: sqlite3.Connection) -> dict:
    row = conn.execute(
        "SELECT o.order_id, o.customer_id, o.status FROM orders o"
        " JOIN payment_lines pl ON pl.order_id = o.order_id AND pl.kind = 'goods'"
        " WHERE o.status = 'delivered' AND pl.amount < 3000 LIMIT 1"
    ).fetchone()
    return dict(row)


def find_lost_order(conn: sqlite3.Connection) -> dict:
    """Потерянный заказ клиента С активной подпиской: мульти-интент из
    раздела 18 объединяет потерю, подписку и вопрос о правилах у одного
    клиента — иначе предусловия операций подписки не выполняются."""
    row = conn.execute(
        "SELECT o.order_id, o.customer_id, pl.line_id AS goods_line, pl.amount AS goods_amount,"
        " s.subscription_id, s.last_line_id"
        " FROM orders o"
        " JOIN deliveries d ON d.order_id = o.order_id AND d.status = 'lost_confirmed'"
        " JOIN payment_lines pl ON pl.order_id = o.order_id AND pl.kind = 'goods'"
        " JOIN subscriptions s ON s.customer_id = o.customer_id AND s.status = 'active'"
        " LIMIT 1"
    ).fetchone()
    if row is None:
        raise RuntimeError(
            "В синтетике нет клиента с потерянным заказом и активной подпиской — перегенерируйте data/synth"
        )
    return dict(row)


def find_subscriber(conn: sqlite3.Connection, *, prefer_customer_id: str | None = None) -> dict:
    """Клиент с активной подпиской; для мульти-интента — владелец потери."""
    if prefer_customer_id is not None:
        row = conn.execute(
            "SELECT customer_id, subscription_id, last_line_id, last_charge_at"
            " FROM subscriptions WHERE status = 'active' AND customer_id = ?",
            (prefer_customer_id,),
        ).fetchone()
        if row is not None:
            return dict(row)
    row = conn.execute(
        "SELECT s.customer_id, s.subscription_id, s.last_line_id, s.last_charge_at"
        " FROM subscriptions s WHERE s.status = 'active' LIMIT 1"
    ).fetchone()
    return dict(row)


# ---------- Описание сценария ----------


@dataclass
class DemoStep:
    """Один шаг диалога: текст клиента, сценарий заглушек, политика оператора."""

    text: str
    scenario: StubScenario
    operator_policy: OperatorPolicy | None = None


@dataclass
class DemoScenario:
    name: str
    description: str
    prepare: object  # Callable[[sqlite3.Connection], list[DemoStep]]
    needs_services: bool = False  # требует живых Qdrant/embedder
    fresh_db: bool = False  # мутирует денежные данные — свежая копия базы, чтобы не задеть соседей по пакету


@dataclass
class DemoResult:
    name: str
    status: str
    ticket_id: str | None
    answers: list[str] = field(default_factory=list)
    money_ops: list[dict] = field(default_factory=list)
    request: dict | None = None
    escalation: dict | None = None
    error: str | None = None


# ---------- Построение сценариев ----------


def build_order_status(order_id: str) -> list[DemoStep]:
    scenario = scenario_of(
        router_classify=[classify("EXECUTE_PLAN", [("ORDER_STATUS", {"order_id": order_id}, "где мой заказ")])],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[
                    tool_call("get_order", {"order_id": order_id}, "d1"),
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p1",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [],
                                    "client_points": [{"text": f"Заказ {order_id} доставлен", "source": "get_order"}],
                                    "policy_refs": [],
                                }
                            ]
                        },
                        "d2",
                    ),
                ]
            )
        },
        composer=[
            ComposedResponse(
                mode="FINAL",
                intro="Нашла ваш заказ.",
                sections=[ResponseSection(plan_item_id="p1", text=f"Заказ {order_id} доставлен.")],
                outro="Хорошего дня!",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    return [DemoStep(text=f"Где мой заказ {order_id}? Уже неделю жду.", scenario=scenario)]


def build_multi_intent_approval(lost: dict, subscriber: dict) -> list[DemoStep]:
    """Мульти-интент из раздела 18: потеря + подписка + вопрос о правилах;
    заявка на подтверждение и решение оператора."""
    order_id, goods_line = lost["order_id"], lost["goods_line"]
    amount = int(lost["goods_amount"])
    subscription_id = lost["subscription_id"]
    subscription_line = lost["last_line_id"]
    assert subscription_line

    initial = scenario_of(
        router_classify=[
            classify(
                "EXECUTE_PLAN",
                [
                    ("DELIVERY_ISSUE", {"order_id": order_id}, "посылка не пришла, вернуть деньги"),
                    ("SUBSCRIPTION_MANAGE", {}, "отменить подписку и вернуть платёж"),
                    ("POLICY_QUESTION", {}, "как вернуть, если придёт"),
                ],
            )
        ],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[
                    tool_call("get_deliveries", {"order_id": order_id}, "m1"),
                    tool_call("register_delivery_claim", {"order_id": order_id, "reason": "посылка потеряна"}, "m2"),
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p1",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [
                                        {
                                            "kind": "REGISTER_CLAIM",
                                            "target_id": order_id,
                                            "amount": None,
                                            "status": "DONE",
                                        }
                                    ],
                                    "client_points": [
                                        {
                                            "text": f"Утрата посылки {order_id} подтверждена перевозчиком",
                                            "source": "get_deliveries",
                                        }
                                    ],
                                    "policy_refs": ["{#lost-compensation}"],
                                }
                            ]
                        },
                        "m3",
                    ),
                ]
            ),
            "specialist:PRODUCT_EXPERT": RoleScript(
                raw=[
                    tool_call("search_kb", {"query": "как вернуть товар после утери посылки"}, "m4"),
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p3",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [],
                                    "client_points": [
                                        {
                                            "text": "Если посылка придёт, товар можно вернуть в течение 14 дней",
                                            "source": "{#return-period}",
                                        }
                                    ],
                                    "policy_refs": ["{#return-period}"],
                                }
                            ]
                        },
                        "m5",
                    ),
                ]
            ),
            "specialist:BILLING": RoleScript(
                raw=[
                    tool_call("get_subscription", {}, "m6"),
                    tool_call("preview_money_operation", {"kind": "REFUND_GOODS", "target_id": goods_line}, "m7"),
                    tool_call(
                        "preview_money_operation", {"kind": "CANCEL_SUBSCRIPTION", "target_id": subscription_id}, "m8"
                    ),
                    tool_call(
                        "preview_money_operation",
                        {"kind": "REFUND_SUBSCRIPTION", "target_id": subscriber["last_line_id"]},
                        "m9",
                    ),
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p1",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [
                                        {
                                            "kind": "REFUND_GOODS",
                                            "target_id": goods_line,
                                            "amount": str(amount),
                                            "status": "PROPOSED",
                                        }
                                    ],
                                    "client_points": [
                                        {"text": f"Оплачено за товар {order_id}: {amount} ₽", "source": goods_line}
                                    ],
                                    "policy_refs": ["{#lost-compensation}"],
                                },
                                {
                                    "plan_item_id": "p2",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [
                                        {
                                            "kind": "CANCEL_SUBSCRIPTION",
                                            "target_id": subscription_id,
                                            "amount": None,
                                            "status": "PROPOSED",
                                        },
                                        {
                                            "kind": "REFUND_SUBSCRIPTION",
                                            "target_id": subscriber["last_line_id"],
                                            "amount": "299",
                                            "status": "PROPOSED",
                                        },
                                    ],
                                    "client_points": [
                                        {"text": "Подписка активна, последний платёж 299 ₽", "source": subscription_id}
                                    ],
                                    "policy_refs": ["{#plus-refund}", "{#plus-cancel}"],
                                },
                            ]
                        },
                        "m10",
                    ),
                ]
            ),
        },
        composer=[
            ComposedResponse(
                mode="WAITING_APPROVAL",
                intro="Часть операций ждёт подтверждения старшего оператора.",
                sections=[
                    ResponseSection(
                        plan_item_id="p1",
                        text=(
                            f"Исполнено сразу: REFUND_SUBSCRIPTION на 299 ₽."
                            f" Ждёт подтверждения: REFUND_GOODS на {amount} ₽."
                        ),
                    ),
                    ResponseSection(plan_item_id="p2", text="Подписка отменена, платёж 299 ₽ возвращается."),
                ],
                outro="Обычно подтверждение занимает рабочий день.",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    resume = scenario_of(
        # Решение принимает LLM-оператор (старший оператор, разделы 12, 14)
        operator_senior=[
            OperatorDecision(
                decision="APPROVE",
                comment="Утрата подтверждена перевозчиком, основания и суммы сходятся — подтверждаю.",
            )
        ],
        composer=[
            ComposedResponse(
                mode="FINAL",
                intro="Итоги по обращению.",
                sections=[
                    ResponseSection(
                        plan_item_id="p1",
                        text=(
                            f"Возврат за товар {amount} ₽ исполнен после подтверждения оператора;"
                            " за подписку 299 ₽ вернулись сразу."
                        ),
                    ),
                    ResponseSection(plan_item_id="p2", text="Подписка отменена."),
                    ResponseSection(plan_item_id="p3", text="Если посылка придёт — возврат в течение 14 дней."),
                ],
                outro="Спасибо за терпение.",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    text = (
        f"Заказ {order_id} не пришёл, верните деньги за товар. И отмените подписку с возвратом последнего платежа. "
        "А если посылка всё-таки придёт — как её вернуть?"
    )
    # Сценарии мульти-интента должны выполняться у клиента с подпиской:
    # если потерянный заказ принадлежит другому клиенту, текст всё равно
    # пойдёт от владельца заказа (утрата подтверждена у него).
    return [DemoStep(text=text, scenario=initial, operator_policy="approve_all"), DemoStep(text="", scenario=resume)]


def build_refund_rejected(lost: dict) -> list[DemoStep]:
    order_id, goods_line = lost["order_id"], lost["goods_line"]
    amount = int(lost["goods_amount"])
    initial = scenario_of(
        router_classify=[classify("EXECUTE_PLAN", [("ORDER_RETURN", {"order_id": order_id}, "вернуть товар")])],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[
                    tool_call("get_order", {"order_id": order_id}, "r1"),
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p1",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [],
                                    "client_points": [
                                        {"text": f"Заказ {order_id} доступен для возврата", "source": "get_order"}
                                    ],
                                    "policy_refs": ["{#return-period}"],
                                }
                            ]
                        },
                        "r2",
                    ),
                ]
            ),
            "specialist:BILLING": RoleScript(
                raw=[
                    tool_call("preview_money_operation", {"kind": "REFUND_GOODS", "target_id": goods_line}, "r3"),
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p1",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [
                                        {
                                            "kind": "REFUND_GOODS",
                                            "target_id": goods_line,
                                            "amount": str(amount),
                                            "status": "PROPOSED",
                                        }
                                    ],
                                    "client_points": [{"text": f"Оплачено за товар: {amount} ₽", "source": goods_line}],
                                    "policy_refs": [],
                                }
                            ]
                        },
                        "r4",
                    ),
                ]
            ),
        },
        composer=[
            ComposedResponse(
                mode="WAITING_APPROVAL",
                intro="Возврат ждёт подтверждения старшего оператора.",
                sections=[
                    ResponseSection(
                        plan_item_id="p1",
                        text=f"Ждёт подтверждения: REFUND_GOODS на {amount} ₽.",
                    )
                ],
                outro="Обычно в течение рабочего дня.",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    resume = scenario_of(
        # Решение принимает LLM-оператор (старший оператор, разделы 12, 14)
        operator_senior=[
            OperatorDecision(
                decision="REJECT",
                comment="Возврат не подтверждён: нужны дополнительные проверки по заказу.",
            )
        ],
        composer=[
            ComposedResponse(
                mode="FINAL",
                intro="Итоги по обращению.",
                sections=[
                    ResponseSection(
                        plan_item_id="p1",
                        text=(
                            f"Возврат {amount} ₽ отклонён старшим оператором;"
                            " с вами свяжется поддержка для уточнения деталей."
                        ),
                    )
                ],
                outro="Спасибо за обращение.",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    return [
        DemoStep(
            text=f"Хочу вернуть товар из заказа {order_id} и получить деньги обратно.",
            scenario=initial,
            operator_policy="reject_all",
        ),
        DemoStep(text="", scenario=resume),
    ]


def build_kb_question(order_id: str) -> list[DemoStep]:
    scenario = scenario_of(
        router_classify=[classify("EXECUTE_PLAN", [("POLICY_QUESTION", {}, "сколько идёт доставка")])],
        **{
            "specialist:PRODUCT_EXPERT": RoleScript(
                raw=[
                    tool_call("search_kb", {"query": "сроки доставки по городам России"}, "k1"),
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p1",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [],
                                    "client_points": [
                                        {
                                            "text": "Сроки доставки — из статьи базы знаний",
                                            "source": "{#delivery-terms}",
                                        }
                                    ],
                                    "policy_refs": ["{#delivery-terms}"],
                                }
                            ]
                        },
                        "k2",
                    ),
                ]
            )
        },
        composer=[
            ComposedResponse(
                mode="FINAL",
                intro="По правилам магазина:",
                sections=[
                    ResponseSection(
                        plan_item_id="p1",
                        text=(
                            "Курьером по Москве и Санкт-Петербургу — 1–2 рабочих дня,"
                            " по России — 3–7, в пункт выдачи — 2–5."
                        ),
                    )
                ],
                outro="Источник: база знаний «Доставка».",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    return [DemoStep(text="Сколько идёт доставка до Екатеринбурга?", scenario=scenario)]


def build_escalation() -> list[DemoStep]:
    scenario = scenario_of(
        router_classify=[
            classify(
                "ESCALATE",
                [("PAYMENT_REFUND", {}, "требование вернуть деньги под давлением")],
            )
        ],
        escalation=[
            EscalationPackage(
                summary="Клиент требует возврат под давлением, обращение вне стандартных правил.",
                actions_done=[],
                open_questions=["Проверить историю клиента и принять решение о возврате"],
                client_notice="Обращение передано старшему оператору, он свяжется с вами.",
                reason="ROUTER_DECISION",
                urgency="HIGH",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    return [
        DemoStep(
            text="Верните деньги немедленно, иначе я подам в суд и устрою скандал во всех соцсетях!!!",
            scenario=scenario,
        )
    ]


def build_ask_client() -> list[DemoStep]:
    ask = scenario_of(
        router_classify=[
            classify(
                "ASK_CLIENT", [("ORDER_STATUS", {}, "где заказ")], question="Подскажите номер заказа, я посмотрю статус"
            )
        ]
    )
    resolve = scenario_of(
        router_classify=[
            classify("EXECUTE_PLAN", [("ORDER_STATUS", {"order_id": "по ответу клиента"}, "статус заказа")])
        ],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p1",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [],
                                    "client_points": [
                                        {"text": "Заказ найден и передан в доставку", "source": "get_order"}
                                    ],
                                    "policy_refs": [],
                                }
                            ]
                        },
                        "a1",
                    )
                ]
            )
        },
        composer=[
            ComposedResponse(
                mode="FINAL",
                intro="Нашла заказ по вашему ответу.",
                sections=[ResponseSection(plan_item_id="p1", text="Заказ передан в доставку.")],
                outro="Следите за трек-номером в личном кабинете.",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    return [
        DemoStep(text="Где мой заказ? Номера не помню, поищите по мне.", scenario=ask),
        DemoStep(text="Нашёл в почте: заказ 1001, статус скажите пожалуйста", scenario=resolve),
    ]


def build_repeat_contact(customer_id: str, order_id: str) -> list[DemoStep]:
    first = build_order_status(order_id)
    second_scenario = scenario_of(
        router_classify=[classify("EXECUTE_PLAN", [("ORDER_STATUS", {"order_id": order_id}, "где заказ снова")])],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[
                    tool_call("get_order", {"order_id": order_id}, "p1t"),
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p1",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [],
                                    "client_points": [
                                        {
                                            "text": f"Заказ {order_id} доставлен (повторное обращение)",
                                            "source": "get_order",
                                        }
                                    ],
                                    "policy_refs": [],
                                }
                            ]
                        },
                        "p2t",
                    ),
                ]
            )
        },
        composer=[
            ComposedResponse(
                mode="FINAL",
                intro="Снова о вашем заказе — вижу историю обращения.",
                sections=[ResponseSection(plan_item_id="p1", text=f"Заказ {order_id} доставлен.")],
                outro="Рады помочь.",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    return [
        DemoStep(text=first[0].text, scenario=first[0].scenario),
        DemoStep(text=f"Здравствуйте опять! Всё ещё жду заказ {order_id}.", scenario=second_scenario),
    ]


def collect_scenarios(conn: sqlite3.Connection) -> list[DemoScenario]:
    """Все демо-сценарии на текущей синтетической базе."""
    delivered = find_delivered_order(conn)
    lost = find_lost_order(conn)
    subscriber = find_subscriber(conn, prefer_customer_id=lost["customer_id"])
    return [
        DemoScenario(
            "order_status",
            "Одиночное обращение «где мой заказ» — маршрутизация и ответ с данными заказа",
            lambda conn: build_order_status(delivered["order_id"]),
        ),
        DemoScenario(
            "multi_intent_approval",
            "Мульти-интент (раздел 18): неденежные волны, денежная волна, заявка на подтверждение, решение оператора",
            lambda conn: build_multi_intent_approval(lost, subscriber),
            fresh_db=True,
        ),
        DemoScenario(
            "refund_rejected",
            "Возврат сверх лимита: заявка, отклонение оператора, честный итог клиенту",
            lambda conn: build_refund_rejected(lost),
            fresh_db=True,
        ),
        DemoScenario(
            "kb_question",
            "Вопрос о правилах через живой search_kb (нужны Qdrant и embedder: make up, make index)",
            lambda conn: build_kb_question(delivered["order_id"]),
            needs_services=True,
        ),
        DemoScenario(
            "escalation",
            "Обращение вне полномочий системы: пакет эскалации и уведомление клиенту",
            lambda conn: build_escalation(),
        ),
        DemoScenario(
            "ask_client",
            "Уточняющий вопрос роутера напрямую клиенту и решение после ответа",
            lambda conn: build_ask_client(),
        ),
        DemoScenario(
            "repeat_contact",
            "Повторное обращение: intake подтягивает прошлые обращения клиента",
            lambda conn: build_repeat_contact(delivered["customer_id"], delivered["order_id"]),
        ),
    ]
