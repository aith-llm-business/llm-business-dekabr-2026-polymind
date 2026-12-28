"""Смоук волны 2: мульти-интентное обращение по мотивам раздела 18 на
заглушках доходит до заявки на подтверждение.

Состав обращения (по фикстуре cust-boris):
- DELIVERY_ISSUE: заказ ord-2001, потеря подтверждена перевозчиком;
- SUBSCRIPTION_MANAGE: отмена подписки с возвратом последнего платежа (299 ₽);
- POLICY_QUESTION: правила возврата (база знаний).

Денежная волна: возврат товара 7990 ₽ сверх лимита → заявка оператору,
отмена подписки и возврат 299 ₽ — в пределах лимита, исполняются сразу.
Тикет останавливается на interrupt() в money_pause с заявкой в
approval_requests.
"""

from decimal import Decimal

from agents.engine import SupportEngine
from agents.llm_stubs import RoleScript
from agents.schemas import (
    Classification,
    ClassifyOutput,
    ComposedResponse,
    CuratorOutput,
    IntentItem,
    ResponseSection,
)
from retrieval.schemas import RetrievedChunk
from tests.conftest import scenario_of, struct_tool_call, tool_call

MULTI_OUTPUT = ClassifyOutput(
    classification=Classification(
        intents=[
            IntentItem(
                intent="DELIVERY_ISSUE",
                entities={"order_id": "ord-2001"},
                brief="посылка не пришла, хочет вернуть деньги",
            ),
            IntentItem(
                intent="SUBSCRIPTION_MANAGE",
                entities={"subscription_id": "sub-boris"},
                brief="отменить подписку и вернуть последний платёж",
            ),
            IntentItem(
                intent="POLICY_QUESTION",
                entities={},
                brief="как вернуть товар, если посылка всё-таки придёт",
            ),
        ],
        urgency="HIGH",
        sentiment="NEGATIVE",
    ),
    route="EXECUTE_PLAN",
    reason="мульти-интентное обращение: потеря посылки, подписка, вопрос о правилах",
)


def orders_script() -> RoleScript:
    """ORDERS: подтверждает потерю и регистрирует претензию."""
    return RoleScript(
        raw=[
            tool_call("get_deliveries", {"order_id": "ord-2001"}, "o1"),
            tool_call(
                "register_delivery_claim", {"order_id": "ord-2001", "reason": "посылка потеряна перевозчиком"}, "o2"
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
                                    "kind": "REGISTER_CLAIM",
                                    "target_id": "ord-2001",
                                    "amount": None,
                                    "status": "DONE",
                                }
                            ],
                            "client_points": [
                                {
                                    "text": ("Утрата посылки ord-2001 подтверждена перевозчиком 20.12.2026"),
                                    "source": "orders_tool:get_deliveries",
                                },
                                {
                                    "text": "Претензия по доставке зарегистрирована",
                                    "source": "orders_tool:register_delivery_claim",
                                },
                            ],
                            "policy_refs": ["{#lost-compensation}"],
                        }
                    ]
                },
                "o3",
            ),
        ],
        structured=[],
    )


def product_script() -> RoleScript:
    """PRODUCT_EXPERT: находит правила возврата в базе знаний."""
    return RoleScript(
        raw=[
            tool_call("search_kb", {"query": "как вернуть товар если посылка потеряна"}, "k1"),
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
                                    "text": (
                                        "Если посылка придёт, товар можно вернуть в течение 14 дней с момента получения"
                                    ),
                                    "source": "{#return-period}",
                                }
                            ],
                            "policy_refs": ["{#return-period}"],
                        }
                    ]
                },
                "k2",
            ),
        ],
        structured=[],
    )


def billing_script() -> RoleScript:
    """BILLING: читает подписку и платежи, готовит операции (PROPOSED)."""
    return RoleScript(
        raw=[
            tool_call("get_subscription", {}, "b1"),
            tool_call("get_payment_lines", {"order_id": "ord-2001"}, "b2"),
            tool_call("preview_money_operation", {"kind": "REFUND_GOODS", "target_id": "pl-2001-goods"}, "b3"),
            tool_call("preview_money_operation", {"kind": "CANCEL_SUBSCRIPTION", "target_id": "sub-boris"}, "b4"),
            tool_call("preview_money_operation", {"kind": "REFUND_SUBSCRIPTION", "target_id": "pl-sub-boris"}, "b5"),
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
                                    "target_id": "pl-2001-goods",
                                    "amount": "7990",
                                    "status": "PROPOSED",
                                }
                            ],
                            "client_points": [
                                {
                                    "text": "Оплачено за товар ord-2001: 7990 ₽",
                                    "source": "pl-2001-goods",
                                }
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
                                    "target_id": "sub-boris",
                                    "amount": None,
                                    "status": "PROPOSED",
                                },
                                {
                                    "kind": "REFUND_SUBSCRIPTION",
                                    "target_id": "pl-sub-boris",
                                    "amount": "299",
                                    "status": "PROPOSED",
                                },
                            ],
                            "client_points": [
                                {
                                    "text": "Подписка активна, последний платёж 299 ₽ 23.12.2026",
                                    "source": "sub-boris",
                                }
                            ],
                            "policy_refs": ["{#plus-refund}", "{#plus-cancel}"],
                        },
                    ]
                },
                "b6",
            ),
        ],
        structured=[],
    )


def composer_waiting() -> RoleScript:
    return RoleScript(
        raw=[],
        structured=[
            ComposedResponse(
                mode="WAITING_APPROVAL",
                intro="Часть операций по обращению ждёт подтверждения старшего оператора.",
                sections=[
                    ResponseSection(
                        plan_item_id="p1",
                        text=(
                            "Исполнено сразу: REFUND_SUBSCRIPTION на 299 ₽."
                            " Ждёт подтверждения старшего оператора: REFUND_GOODS на 7990 ₽."
                        ),
                    ),
                    ResponseSection(
                        plan_item_id="p2",
                        text="Подписка отменена, платёж 299 ₽ возвращается.",
                    ),
                ],
                outro="Вернёмся с итогом после подтверждения, обычно в течение рабочего дня.",
            )
        ],
    )


async def test_multi_intent_reaches_approval_request(store, tmp_path, monkeypatch):
    """Веер: ORDERS и PRODUCT_EXPERT параллельно; денежная волна после
    неденежной; сверхлимитный возврат — заявка, тикет на паузе."""
    # Живой вызов инструмента search_kb без сервисов: подменяем только ядро поиска
    from tools import kb as kb_module

    def fake_search_kb(query: str, top_k: int = 5):
        return [
            RetrievedChunk(
                chunk_id="return-period",
                text="Товар можно вернуть в течение 14 дней с момента получения.",
                article_title="Возврат товаров",
                heading="Срок возврата товара",
                source_file="returns.md",
                score=0.76,
            )
        ]

    monkeypatch.setattr(kb_module, "_search_kb", fake_search_kb)

    scenario = scenario_of(
        router_classify=[MULTI_OUTPUT],
        **{
            "specialist:ORDERS": orders_script(),
            "specialist:PRODUCT_EXPERT": product_script(),
            "specialist:BILLING": billing_script(),
        },
        composer=composer_waiting(),
        curator=[CuratorOutput(facts=[])],
    )
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        result = await engine.start_ticket(
            "cust-boris",
            "Заказ ord-2001 не пришёл, отмените подписку и верните деньги. А если придёт — как вернуть?",
            scenario=scenario,
        )

    # Тикет на паузе подтверждения
    assert result.status == "INTERRUPTED", result.state.get("next_step")
    assert len(result.interrupts) == 1
    payload = result.interrupts[0]
    assert payload["operations"][0]["kind"] == "REFUND_GOODS"

    # Заявка записана ДО паузы, статус PENDING
    request = store.latest_approval_request(result.ticket_id)
    assert request is not None and request["status"] == "PENDING"
    assert request["dedup_key"] == f"{result.ticket_id}:{result.state['wave_index']}"

    # В пределах лимита исполнено сразу, сверхлимитное ждёт
    ops = {row["kind"]: row for row in store.get_money_operations(result.ticket_id)}
    assert ops["CANCEL_SUBSCRIPTION"]["status"] == "DONE"
    assert ops["REFUND_SUBSCRIPTION"]["status"] == "DONE"
    assert Decimal(str(ops["REFUND_SUBSCRIPTION"]["amount"])) == Decimal("299")
    assert ops["REFUND_GOODS"]["status"] == "AWAITING_APPROVAL"
    assert ops["REFUND_GOODS"]["approval_request_id"] == request["request_id"]

    # Волны: неденежная (1), затем денежная (2)
    assert result.state["wave_index"] == 2
    # Промежуточный ответ клиенту в режиме WAITING_APPROVAL
    responses = result.state["responses"]
    assert responses[-1].mode == "WAITING_APPROVAL"
    # Претензия зарегистрирована ORDERS, отчёты обеих веток в журнале
    claims = list(store.conn.execute("SELECT * FROM delivery_claims"))
    assert len(claims) == 1 and claims[0]["order_id"] == "ord-2001"
    specialists = {row["specialist"] for row in store.conn.execute("SELECT specialist FROM specialist_reports")}
    assert {"ORDERS", "PRODUCT_EXPERT", "BILLING"} <= specialists
