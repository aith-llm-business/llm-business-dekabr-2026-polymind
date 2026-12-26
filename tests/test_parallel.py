"""Параллельная работа (раздел 12, опыт §21): 20 тикетов на одном движке с
AsyncSqliteSaver — ни одной потерянной ветки или записи."""

import asyncio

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

TICKETS = 20


def scenario_for_order_status(order_id: str):
    """Полный сценарий одиночного тикета «где мой заказ» для одного клиента."""
    classify = ClassifyOutput(
        classification=Classification(
            intents=[IntentItem(intent="ORDER_STATUS", entities={"order_id": order_id}, brief="где заказ")],
            urgency="LOW",
            sentiment="NEUTRAL",
        ),
        route="EXECUTE_PLAN",
        reason="статус заказа",
    )
    return scenario_of(
        router_classify=[classify],
        **{
            "specialist:ORDERS": _orders_script(order_id),
        },
        composer=_composer_script(order_id),
        curator=[CuratorOutput(facts=[])],
    )


def _orders_script(order_id: str) -> RoleScript:
    return RoleScript(
        raw=[
            tool_call("get_order", {"order_id": order_id}, "c1"),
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
                            "client_points": [{"text": f"Заказ {order_id} в пути", "source": "get_order"}],
                            "policy_refs": [],
                        }
                    ]
                },
                "c2",
            ),
        ],
        structured=[],
    )


def _composer_script(order_id: str) -> RoleScript:
    return RoleScript(
        raw=[],
        structured=[
            ComposedResponse(
                mode="FINAL",
                intro="Статус заказа:",
                sections=[ResponseSection(plan_item_id="p1", text=f"Заказ {order_id} в пути.")],
                outro="Ждём доставки.",
            )
        ],
    )


async def test_twenty_parallel_tickets(store, tmp_path):
    customers = ["cust-anna", "cust-boris"]
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        tasks = [
            engine.start_ticket(
                customers[i % 2],
                f"Где мой заказ ord-1001? (тикет {i})",
                scenario=scenario_for_order_status("ord-1001"),
            )
            for i in range(TICKETS)
        ]
        results = await asyncio.gather(*tasks)

    assert all(result.status == "RESOLVED" for result in results), [
        (r.ticket_id, r.status) for r in results if r.status != "RESOLVED"
    ]

    # Все ветки дошли до конца, журнал не потерял записей
    def count(sql: str) -> int:
        return store.conn.execute(sql).fetchone()["n"]

    router_rows = count("SELECT COUNT(*) AS n FROM router_calls")
    report_rows = count("SELECT COUNT(*) AS n FROM specialist_reports")
    outcome_rows = count("SELECT COUNT(*) AS n FROM ticket_outcomes")
    assert router_rows == TICKETS
    assert report_rows == TICKETS
    assert outcome_rows == TICKETS
    ticket_ids = {result.ticket_id for result in results}
    assert len(ticket_ids) == TICKETS
