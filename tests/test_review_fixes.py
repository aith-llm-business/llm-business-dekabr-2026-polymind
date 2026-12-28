"""Тесты устранения замечаний ревью: слияние плана на живом пути, метрики
ticket_outcomes, запрет исполнения без записанного решения, сверка обещаний
с policy_refs, представление intent_mix."""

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
from tests.conftest import scenario_of, struct_tool_call, tool_call
from tests.test_smoke_multi_intent import (
    MULTI_OUTPUT,
    billing_script,
    composer_waiting,
    orders_script,
    product_script,
)


def test_intent_mix_includes_router_calls(store):
    """Представление intent_mix (§16) группирует router_calls и ticket_outcomes."""
    store.log_router_call(
        ticket_id="t-mix",
        model="stub-medium",
        route="EXECUTE_PLAN",
        output={
            "classification": {"intents": [{"intent": "ORDER_STATUS"}]},
            "route": "EXECUTE_PLAN",
            "reason": "r",
        },
        valid=True,
        latency_ms=1.0,
    )
    store.log_router_call(
        ticket_id="t-mix2",
        model="stub-medium",
        route="ESCALATE",
        output={"classification": {"intents": [{"intent": "OTHER"}]}, "route": "ESCALATE", "reason": "r"},
        valid=False,
        latency_ms=1.0,
    )
    store.record_outcome(ticket_id="t-mix", outcome="RESOLVED", intents=["ORDER_STATUS"], customer_id="c1")
    row = store.conn.execute("SELECT * FROM intent_mix WHERE intent = 'ORDER_STATUS'").fetchone()
    assert row["tickets"] == 1 and row["classify_calls"] == 1 and row["invalid_classify"] == 0
    other = store.conn.execute("SELECT * FROM intent_mix WHERE intent = 'OTHER'").fetchone()
    assert other["invalid_classify"] == 1


async def test_outcome_records_calls_tokens_duration(store, tmp_path):
    """ticket_outcomes (§16–17): число вызовов, токены и время тикета."""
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
        result = await engine.start_ticket("cust-boris", "Заказ не пришёл, отмените подписку.", scenario=scenario)
    assert result.status == "INTERRUPTED"
    outcome = store.get_outcomes(result.ticket_id)[-1]
    assert outcome["model_calls"] is not None and outcome["model_calls"] >= 4  # router + 3 специалиста
    assert outcome["duration_ms"] is not None and outcome["duration_ms"] >= 0


async def test_execution_blocked_without_recorded_decision(store, tmp_path):
    """§8: заявка APPROVED без строки решения не исполняется (защита от
    нарушения инварианта), операции помечаются SKIPPED."""
    from tests.test_approval_flow import start_paused_ticket

    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        request_id = result.interrupts[0]["request_id"]
        # Инвариант нарушен извне: статус APPROVED без записи в approval_decisions
        store.conn.execute(
            "UPDATE approval_requests SET status = 'APPROVED', decided_at = '2026-12-26T12:00:00+00:00'"
            " WHERE request_id = ?",
            (request_id,),
        )
        resume_scenario = scenario_of(
            composer=[
                ComposedResponse(
                    mode="FINAL",
                    intro="Итоги.",
                    sections=[ResponseSection(plan_item_id="p1", text="Возврат не исполнен: нет решения оператора.")],
                    outro="Конец.",
                )
            ],
            curator=[CuratorOutput(facts=[])],
        )
        final = await engine.resume(result.ticket_id, scenario=resume_scenario)
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED", final.state.get("next_step")
    ops = {row["kind"]: row for row in store.get_money_operations(result.ticket_id)}
    assert ops["REFUND_GOODS"]["status"] == "SKIPPED"
    assert ops["REFUND_GOODS"]["verdict_reason"] == "NO_OPERATOR_DECISION"
    # Товар не возвращался
    assert store.get_payment_line("pl-2001-goods")["status"] == "paid"


async def test_merge_keeps_done_item_when_intent_disappears(store, tmp_path):
    """P1-ревью: правило «интент исчез, но действие уже выполнено» работает
    на живом пути — пункт с исполненным действием не становится WITHDRAWN."""
    first = scenario_of(
        router_classify=[
            ClassifyOutput(
                classification=Classification(
                    intents=[
                        IntentItem(intent="ORDER_CANCEL", entities={"order_id": "ord-2002"}, brief="отмените заказ")
                    ],
                    urgency="LOW",
                    sentiment="NEUTRAL",
                ),
                route="EXECUTE_PLAN",
                reason="r",
            )
        ],
        **{
            "specialist:BILLING": RoleScript(
                raw=[
                    tool_call("preview_money_operation", {"kind": "REFUND_GOODS", "target_id": "pl-2002-goods"}, "b1"),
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
                                            "target_id": "pl-2002-goods",
                                            "amount": "1500",
                                            "status": "PROPOSED",
                                        }
                                    ],
                                    "client_points": [{"text": "Оплачено за товар: 1500 ₽", "source": "pl-2002-goods"}],
                                    "policy_refs": [],
                                }
                            ]
                        },
                        "b2",
                    ),
                ]
            ),
            "specialist:ORDERS": RoleScript(
                raw=[
                    tool_call("register_order_cancellation", {"order_id": "ord-2002"}, "c1"),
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
                                            "kind": "CANCEL_ORDER",
                                            "target_id": "ord-2002",
                                            "amount": None,
                                            "status": "DONE",
                                        }
                                    ],
                                    "client_points": [
                                        {"text": "Заказ ord-2002 отменён", "source": "register_order_cancellation"}
                                    ],
                                    "policy_refs": [],
                                }
                            ]
                        },
                        "c2",
                    ),
                ]
            ),
        },
        composer=[
            ComposedResponse(
                mode="FINAL",
                intro="Отменено.",
                sections=[ResponseSection(plan_item_id="p1", text="Заказ ord-2002 отменён.")],
                outro="ok",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    follow = scenario_of(
        router_classify=[
            ClassifyOutput(
                classification=Classification(
                    intents=[IntentItem(intent="POLICY_QUESTION", brief="сколько идёт доставка")],
                    urgency="LOW",
                    sentiment="NEUTRAL",
                ),
                route="EXECUTE_PLAN",
                reason="новый вопрос",
            )
        ],
        **{
            "specialist:PRODUCT_EXPERT": RoleScript(
                raw=[
                    struct_tool_call(
                        "SpecialistResult",
                        {
                            "reports": [
                                {
                                    "plan_item_id": "p2",
                                    "status": "RESOLVED",
                                    "failure_kind": None,
                                    "clarification_question": None,
                                    "suggested_intent": None,
                                    "new_intent": None,
                                    "actions": [],
                                    "client_points": [
                                        {"text": "Доставка по Москве 1–2 рабочих дня", "source": "{#delivery-terms}"}
                                    ],
                                    "policy_refs": ["{#delivery-terms}"],
                                }
                            ]
                        },
                        "c3",
                    )
                ]
            )
        },
        composer=[
            ComposedResponse(
                mode="FINAL",
                intro="По срокам:",
                sections=[ResponseSection(plan_item_id="p1", text="Доставка по Москве 1–2 рабочих дня.")],
                outro="ok",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        r1 = await engine.start_ticket("cust-boris", "Отмените заказ ord-2002", scenario=first)
        assert r1.status == "RESOLVED"
        r2 = await engine.respond(r1.ticket_id, "А сколько идёт доставка по Москве?", scenario=follow)
    assert r2.status == "RESOLVED", r2.state.get("next_step")
    plan = r2.state["plan"]
    # Прежний интент исчез, но пункт остался (действие исполнено), новый — решён
    assert plan["p1"].intent.intent == "ORDER_CANCEL"
    assert plan["p1"].status == "RESOLVED"
    assert plan["p2"].intent.intent == "POLICY_QUESTION"
    assert plan["p2"].status == "RESOLVED"


def test_composer_policy_promise_requires_policy_refs():
    """§9: обещание срока без опоры на client_points требует policy_refs."""
    from agents.composer import _validate_response
    from agents.plan import build_plan
    from agents.schemas import ClientPoint, SpecialistReport

    def make_state(policy_refs):
        cls = ClassifyOutput(
            classification=Classification(
                intents=[IntentItem(intent="ORDER_STATUS", brief="b")], urgency="LOW", sentiment="NEUTRAL"
            ),
            route="EXECUTE_PLAN",
            reason="r",
        )
        plan = build_plan(cls)
        plan["p1"].status = "RESOLVED"
        report = SpecialistReport(
            plan_item_id="p1",
            status="RESOLVED",
            failure_kind=None,
            clarification_question=None,
            suggested_intent=None,
            new_intent=None,
            actions=[],
            client_points=[ClientPoint(text="Заказ доставлен", source="get_order")],
            policy_refs=policy_refs,
        )
        return {"plan": plan, "classification": cls, "reports": [report]}

    response = ComposedResponse(
        mode="FINAL",
        intro="и",
        sections=[ResponseSection(plan_item_id="p1", text="Заказ доставлен, деньги вернутся в течение 3 дней.")],
        outro="о",
    )
    without_refs = _validate_response(make_state([]), response)
    assert any("обещание срока/условия" in remark for remark in without_refs)
    with_refs = _validate_response(
        make_state(["{#refund-timing}"]),
        response,
    )
    assert not any("обещание" in remark for remark in with_refs)
