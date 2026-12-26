"""Тесты волны 2: поведение специалистов в живом графе — веер и гейт,
перенаправление MISROUTED, бюджеты, изоляция историй (раздел 21)."""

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


def classify_of(*intents: str, route: str = "EXECUTE_PLAN") -> ClassifyOutput:
    return ClassifyOutput(
        classification=Classification(
            intents=[IntentItem(intent=intent, brief="клиент спрашивает") for intent in intents],
            urgency="LOW",
            sentiment="NEUTRAL",
        ),
        route=route,  # type: ignore[arg-type]
        reason="тест",
    )


def final_report_tool_call(item_id: str, status: str, **extra) -> object:
    return struct_tool_call(
        "SpecialistResult",
        {
            "reports": [
                {
                    "plan_item_id": item_id,
                    "status": status,
                    "failure_kind": extra.get("failure_kind"),
                    "clarification_question": extra.get("question"),
                    "suggested_intent": extra.get("suggested_intent"),
                    "new_intent": None,
                    "actions": extra.get("actions", []),
                    "client_points": extra.get("points", []),
                    "policy_refs": [],
                }
            ]
        },
        f"final-{item_id}",
    )


def composer_ok(item_id: str) -> RoleScript:
    return RoleScript(
        raw=[],
        structured=[
            ComposedResponse(
                mode="FINAL",
                intro="Готово.",
                sections=[ResponseSection(plan_item_id=item_id, text="Пункт обработан.")],
                outro="Обращайтесь.",
            )
        ],
    )


async def run_engine(store, tmp_path, scenario, text="Тестовое обращение", customer="cust-anna"):
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        return await engine.start_ticket(customer, text, scenario=scenario)


async def test_fan_reports_of_all_branches_reach_gate(store, tmp_path):
    """Веер и decision_gate: отчёты обеих веток доходят до гейта (§21)."""
    scenario = scenario_of(
        router_classify=[classify_of("ORDER_STATUS", "PRODUCT_QUESTION")],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[tool_call("get_order", {"order_id": "ord-1001"}, "c1"), final_report_tool_call("p1", "RESOLVED")]
            ),
            "specialist:PRODUCT_EXPERT": RoleScript(raw=[final_report_tool_call("p2", "RESOLVED")]),
        },
        composer=composer_ok("p1"),
        curator=[CuratorOutput(facts=[])],
    )
    result = await run_engine(store, tmp_path, scenario, "Где заказ ord-1001 и как вернуть товар?")
    assert result.status == "RESOLVED", result.state.get("next_step")
    # Обе ветки отработали, обе — в одной неденежной волне
    assert result.state["wave_index"] == 1
    plan = result.state["plan"]
    assert plan["p1"].status == "RESOLVED" and plan["p2"].status == "RESOLVED"
    specialists = {row["specialist"] for row in store.conn.execute("SELECT specialist FROM specialist_reports")}
    assert specialists == {"ORDERS", "PRODUCT_EXPERT"}


async def test_failing_branch_reaches_gate_and_escalates(store, tmp_path):
    """Ветка с ошибкой тоже доходит до гейта: RESOLVED + FAILED → эскалация."""
    scenario = scenario_of(
        router_classify=[classify_of("ORDER_STATUS", "PRODUCT_QUESTION")],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[
                    tool_call("get_order", {"order_id": "NOPE"}, "c1"),
                    final_report_tool_call("p1", "FAILED", failure_kind="TOOL_ERROR"),
                ]
            ),
            "specialist:PRODUCT_EXPERT": RoleScript(raw=[final_report_tool_call("p2", "RESOLVED")]),
        },
        escalation=[],
    )
    result = await run_engine(store, tmp_path, scenario, "Где заказ и вопрос о правилах?")
    assert result.status == "ESCALATED"
    # Решённая ветка не теряется: отчёт ORDERS и PRODUCT_EXPERT оба в журнале
    rows = list(store.conn.execute("SELECT specialist, status FROM specialist_reports"))
    assert {row["status"] for row in rows} >= {"FAILED", "RESOLVED"}
    # Пакет эскалации записан (раздел 10)
    escalations = list(store.conn.execute("SELECT * FROM escalations"))
    assert len(escalations) == 1 and escalations[0]["reason"] == "SPECIALIST_FAILED"


async def test_misrouted_rerouted_once_then_specialist_answers(store, tmp_path):
    """Перенаправление MISROUTED (§21): пункт уходит нужному специалисту
    один раз; повторного запуска ORDERS по тому же пункту нет."""
    suggested = {"intent": "PRODUCT_QUESTION", "entities": {}, "brief": "вопрос о правилах возврата"}
    scenario = scenario_of(
        router_classify=[classify_of("ORDER_STATUS")],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[final_report_tool_call("p1", "MISROUTED", suggested_intent=suggested)]
            ),
            "specialist:PRODUCT_EXPERT": RoleScript(raw=[final_report_tool_call("p1", "RESOLVED")]),
        },
        composer=composer_ok("p1"),
        curator=[CuratorOutput(facts=[])],
    )
    result = await run_engine(store, tmp_path, scenario, "Где заказ?")
    assert result.status == "RESOLVED", result.state.get("next_step")
    item = result.state["plan"]["p1"]
    assert item.intent.intent == "PRODUCT_QUESTION"
    assert item.reroutes == 1 and item.source == "reroute"
    assert item.specialist == "PRODUCT_EXPERT"
    # ORDERS запускался один раз, PRODUCT_EXPERT — один раз
    orders_reports = [
        r for r in store.conn.execute("SELECT specialist FROM specialist_reports") if r["specialist"] == "ORDERS"
    ]
    product_reports = [
        r
        for r in store.conn.execute("SELECT specialist FROM specialist_reports")
        if r["specialist"] == "PRODUCT_EXPERT"
    ]
    assert len(orders_reports) == 1 and len(product_reports) == 1


async def test_second_misrouted_escalates(store, tmp_path):
    """Второй MISROUTED на том же пункте — эскалация (раздел 7, правило 2)."""
    suggested = {"intent": "PRODUCT_QUESTION", "entities": {}, "brief": "снова мимо"}
    scenario = scenario_of(
        router_classify=[classify_of("ORDER_STATUS")],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[
                    final_report_tool_call("p1", "MISROUTED", suggested_intent=suggested),
                    # После перенаправления пункт уходит PRODUCT_EXPERT; здесь
                    # ORDERS больше не запускается — это просто запасной ответ
                    final_report_tool_call("p1", "MISROUTED", suggested_intent=suggested),
                ]
            ),
            "specialist:PRODUCT_EXPERT": RoleScript(
                raw=[final_report_tool_call("p1", "MISROUTED", suggested_intent=suggested)]
            ),
        },
        escalation=[],
    )
    result = await run_engine(store, tmp_path, scenario, "Где заказ?")
    assert result.status == "ESCALATED", result.state.get("next_step")
    assert result.state["plan"]["p1"].status == "ESCALATED"


async def test_model_call_limit_no_report_not_exception(store, tmp_path):
    """ModelCallLimitMiddleware exit_behavior='end' (§21): агент без отчёта —
    обёртка формирует FAILED, исключения нет, тикет уходит в эскалацию."""
    # Сценарий, где модель вечно зовёт инструмент: лимит 6 вызовов обрывает цикл
    endless = RoleScript(raw=[tool_call("get_order", {"order_id": "ord-1001"}, f"c{i}") for i in range(20)])
    scenario = scenario_of(
        router_classify=[classify_of("ORDER_STATUS")],
        **{"specialist:ORDERS": endless},
        escalation=[],
    )
    result = await run_engine(store, tmp_path, scenario, "Где заказ ord-1001?")
    assert result.status == "ESCALATED"
    rows = list(store.conn.execute("SELECT status, output FROM specialist_reports"))
    assert len(rows) == 1 and rows[0]["status"] == "FAILED"
    assert '"failure_kind": "OTHER"' in rows[0]["output"]


async def test_specialist_histories_isolated(store, tmp_path):
    """Изоляция специалистов (§21): истории в разных ключах, общего messages
    нет; каждый видит только своё задание."""
    scenario = scenario_of(
        router_classify=[classify_of("ORDER_STATUS", "PRODUCT_QUESTION")],
        **{
            "specialist:ORDERS": RoleScript(
                raw=[tool_call("get_order", {"order_id": "ord-1001"}, "c1"), final_report_tool_call("p1", "RESOLVED")]
            ),
            "specialist:PRODUCT_EXPERT": RoleScript(raw=[final_report_tool_call("p2", "RESOLVED")]),
        },
        composer=composer_ok("p1"),
        curator=[CuratorOutput(facts=[])],
    )
    result = await run_engine(store, tmp_path, scenario, "Где заказ ord-1001 и как вернуть товар?")
    state = result.state
    # Общего ключа messages нет (раздел 3)
    assert "messages" not in state
    # Истории специалиста непустые и не пересекаются
    orders_msgs = state.get("orders_messages") or []
    product_msgs = state.get("product_expert_messages") or []
    assert orders_msgs and product_msgs
    orders_ids = {m.id for m in orders_msgs}
    product_ids = {m.id for m in product_msgs}
    assert not orders_ids & product_ids
    # В задании ORDERS — только его пункт, задание PRODUCT_EXPERT — только его
    from agents.specialists.base import build_task_text

    orders_item = state["plan"]["p1"]
    product_item = state["plan"]["p2"]
    orders_task = build_task_text("ORDERS", [orders_item], state)
    product_task = build_task_text("PRODUCT_EXPERT", [product_item], state)
    assert "p1" in orders_task and "p2" not in orders_task
    assert "p2" in product_task and "p1" not in product_task
