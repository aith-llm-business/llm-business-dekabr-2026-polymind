"""Смоук волны 1: одиночный тикет «где мой заказ» на заглушках проходит
весь путь до композера и куратора (раздел 18, типовой сценарий).

Путь: intake → router (EXECUTE_PLAN) → decision_gate (первая волна) →
OrdersAgent → decision_gate (план исчерпан, денег нет) → composer FINAL →
curator → END.
"""

from agents.engine import SupportEngine
from agents.llm_stubs import RoleScript
from agents.schemas import (
    Classification,
    ClassifyOutput,
    ComposedResponse,
    CuratedFact,
    CuratorOutput,
    IntentItem,
    ResponseSection,
)
from tests.conftest import scenario_of, struct_tool_call, tool_call

ORDER_STATUS_OUTPUT = ClassifyOutput(
    classification=Classification(
        intents=[IntentItem(intent="ORDER_STATUS", entities={"order_id": "ord-1001"}, brief="где заказ 1001")],
        urgency="LOW",
        sentiment="NEUTRAL",
    ),
    route="EXECUTE_PLAN",
    reason="одиночный типовой вопрос о статусе заказа",
)


def orders_script() -> RoleScript:
    return RoleScript(
        raw=[
            tool_call("get_order", {"order_id": "ord-1001"}, "c1"),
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
                                    "text": "Заказ ord-1001 доставлен 03.12.2026 курьером",
                                    "source": "orders_tool:get_order",
                                }
                            ],
                            "policy_refs": [],
                        }
                    ]
                },
                "c2",
            ),
        ],
        structured=[],
    )


def composer_script() -> RoleScript:
    return RoleScript(
        raw=[],
        structured=[
            ComposedResponse(
                mode="FINAL",
                intro="Нашла ваш заказ.",
                sections=[
                    ResponseSection(
                        plan_item_id="p1",
                        text="Заказ ord-1001 доставлен 03.12.2026 курьером.",
                    )
                ],
                outro="Если что-то ещё нужно — пишите.",
            )
        ],
    )


async def test_smoke_single_ticket_reaches_composer(store, tmp_path):
    scenario = scenario_of(
        router_classify=[ORDER_STATUS_OUTPUT],
        **{"specialist:ORDERS": orders_script()},
        composer=composer_script(),
        curator=[CuratorOutput(facts=[CuratedFact(text="Клиент заказывал кофемолку", category="CONTEXT")])],
    )
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        result = await engine.start_ticket("cust-anna", "Где мой заказ ord-1001?", scenario=scenario)

    assert result.status == "RESOLVED", result.state.get("next_step")
    assert result.state["plan"]["p1"].status == "RESOLVED"
    # Веер волн: одна неденежная волна, деньги не запускались
    assert result.state["wave_index"] == 1
    assert result.state["next_step"].mode == "FINAL"
    responses = result.state["responses"]
    assert responses[-1].mode == "FINAL"
    assert {s.plan_item_id for s in responses[-1].sections} == {"p1"}
    assert result.responses[-1].startswith("Нашла ваш заказ")
    # Журнал классификации записан (раздел 16)
    rows = store.conn.execute("SELECT * FROM router_calls").fetchall()
    assert len(rows) == 1 and rows[0]["route"] == "EXECUTE_PLAN" and rows[0]["valid"] == 1
    reports = store.conn.execute("SELECT * FROM specialist_reports").fetchall()
    assert any(row["specialist"] == "ORDERS" for row in reports)
    # Куратор отработал: исход в ticket_outcomes
    outcomes = store.get_outcomes(result.ticket_id)
    assert outcomes and outcomes[-1]["outcome"] == "RESOLVED"
    assert outcomes[-1]["intents"].startswith("[")
