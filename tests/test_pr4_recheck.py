"""Перепроверка ревью PR 4: цель операции, перенаправление на деньги, статусы
отчёта биллинга, повторы одной операции, правки оператора, очередь на старте."""

import asyncio
from datetime import date
from decimal import Decimal

import pytest

from agents.composer import _validate_response
from agents.decision_gate import decide, route_after_decision_gate
from agents.engine import SupportEngine
from agents.money_nodes import _evaluate_split, money_check, money_execute
from agents.runtime import reset_store, set_store
from agents.schemas import ActionRecord, ClientPoint, ComposedResponse, IntentItem, SpecialistResult
from agents.specialists.base import build_task_text, normalize_reports, with_previous_report
from db.seed import build_synth_db
from db.store import Store
from tests.conftest import scenario_of
from tests.test_ask_client import ask_client_output
from tests.test_decision_gate import plan_with, report_of, state_of
from tools.money import ContourOp, apply_operations


@pytest.fixture()
def active_store(store: Store):
    token = set_store(store)
    yield store
    reset_store(token)


def proposed(kind: str, target_id: str) -> ActionRecord:
    return ActionRecord(kind=kind, target_id=target_id, amount=None, status="PROPOSED")


def test_cannot_cancel_foreign_subscription(store: Store):
    store.conn.execute(
        "INSERT INTO subscriptions (subscription_id, customer_id, status, monthly_price)"
        " VALUES ('sub-anna', 'cust-anna', 'active', 299)"
    )
    op = ContourOp("CANCEL_SUBSCRIPTION", "sub-anna")
    result = apply_operations(store, ticket_id="t", customer_id="cust-boris", wave=1, operations=[op])
    assert result[0]["status"] == "SKIPPED"
    assert store.get_subscription("cust-anna")["status"] == "active"


@pytest.mark.parametrize(
    ("kind", "target_id"),
    [
        ("REFUND_SUBSCRIPTION", "pl-2002-goods"),
        ("COMPENSATE_DELIVERY", "pl-2003-goods"),
        ("REFUND_DELIVERY", "pl-2003-goods"),
        ("REFUND_GOODS", "pl-1001-delivery"),
    ],
)
def test_operation_kind_must_match_payment_line(store: Store, kind: str, target_id: str):
    """Правило доставки или подписки нельзя применить к строке товара."""
    store.register_delivery_claim("t", "ord-2003", "lost_parcel")
    customer_id = store.get_payment_line(target_id)["customer_id"]
    op = ContourOp(kind, target_id)
    result = apply_operations(store, ticket_id="t", customer_id=customer_id, wave=1, operations=[op])
    assert result[0]["status"] == "SKIPPED"


def test_reroute_to_money_only_intent_starts_billing():
    plan = plan_with(ORDER_STATUS="IN_PROGRESS")
    plan["p1"].wave = 1
    refund = IntentItem(intent="PAYMENT_REFUND", brief="вернуть деньги")
    result = decide(state_of(plan, [report_of(plan["p1"], "MISROUTED", suggested_intent=refund)], wave=1))
    assert result["next_step"].action == "billing"
    assert route_after_decision_gate({**state_of(plan), **result}) == "billing_agent"


def test_reroute_to_other_escalates():
    plan = plan_with(ORDER_STATUS="IN_PROGRESS")
    plan["p1"].wave = 1
    other = IntentItem(intent="OTHER", brief="не по теме")
    result = decide(state_of(plan, [report_of(plan["p1"], "MISROUTED", suggested_intent=other)], wave=1))
    assert result["next_step"].action == "escalation"


def test_item_without_operations_not_repeated_after_pause():
    """Соседний пункт ждёт оператора: пункт без операций второй раз в биллинг не идёт."""
    plan = plan_with(PAYMENT_REFUND="PENDING", SUBSCRIPTION_MANAGE="PENDING")
    first = decide(state_of(plan))
    p1, p2 = first["plan"].values()
    awaiting = proposed("REFUND_GOODS", "x").model_copy(update={"status": "AWAITING_APPROVAL"})
    reports = [report_of(p1, "RESOLVED", actions=[awaiting]), report_of(p2, "RESOLVED")]
    paused_state = state_of(first["plan"], reports, wave=first["wave_index"])
    paused_state["next_step"] = first["next_step"]
    paused = decide(paused_state)
    assert paused["next_step"].mode == "WAITING_APPROVAL"
    done = awaiting.model_copy(update={"status": "DONE"})
    state = state_of(paused["plan"], [*reports, report_of(p1, "RESOLVED", actions=[done])], wave=paused["wave_index"])
    state["next_step"] = paused["next_step"]
    assert decide(state)["next_step"].mode == "FINAL"


@pytest.mark.parametrize("status", ["NEEDS_CLARIFICATION", "ESCALATE"])
async def test_operations_wait_until_report_is_settled(active_store: Store, status: str):
    """BillingAgent просит уточнение или человека: предложенное не исполняется."""
    plan = plan_with(PAYMENT_REFUND="IN_PROGRESS")
    report = report_of(plan["p1"], status, actions=[proposed("REFUND_GOODS", "pl-1001-goods")])
    state = {**state_of(plan, [report], wave=1), "customer_id": "cust-anna"}
    assert await money_check(state) == {}
    assert active_store.get_money_operations("t-1") == []


def test_same_money_counted_once(active_store: Store):
    """Одна доставка в двух пунктах не съедает лимит дважды и не дублируется в заявке."""
    active_store.register_delivery_claim("t-1", "ord-2003", "lost_parcel")
    state = {**state_of({}), "customer_id": "cust-boris"}
    delivery = [
        proposed("COMPENSATE_DELIVERY", "pl-2003-delivery"),
        proposed("REFUND_DELIVERY", "pl-2003-delivery"),
        proposed("COMPENSATE_DELIVERY", "pl-2003-delivery"),
    ]
    immediate, _, skipped = _evaluate_split(state, delivery)
    assert [op.kind for op in immediate] == ["COMPENSATE_DELIVERY"]
    assert [action.kind for action, _ in skipped] == ["REFUND_DELIVERY"]
    _, deferred, _ = _evaluate_split(state, [proposed("REFUND_GOODS", "pl-2001-goods")] * 2)
    assert len(deferred) == 1


async def test_final_facts_drop_waiting_text(active_store: Store):
    """После решения оператора клиент не читает «ждёт подтверждения»."""
    plan = plan_with(PAYMENT_REFUND="IN_PROGRESS")
    report = report_of(plan["p1"], "RESOLVED", actions=[proposed("REFUND_GOODS", "pl-2001-goods")])
    state = {**state_of(plan, [report], wave=1), "customer_id": "cust-boris"}
    checked = (await money_check(state))["reports"]
    assert "Ждёт подтверждения" in checked[0].client_points[-1].text
    ops = [{"kind": "REFUND_GOODS", "target_id": "pl-2001-goods", "amount": 7990.0}]
    request = active_store.create_approval_request(ticket_id="t-1", wave=1, operations=ops, grounds=[])
    active_store.insert_money_operation(
        ticket_id="t-1",
        wave=1,
        kind="REFUND_GOODS",
        target_id="pl-2001-goods",
        retry_key="t-1:REFUND_GOODS:pl-2001-goods",
        amount=Decimal("7990"),
        verdict_reason="AMOUNT_OVER_LIMIT",
        status="AWAITING_APPROVAL",
    )
    active_store.claim_request(request["request_id"], "op", 15)
    active_store.decide_request(request["request_id"], decision="APPROVE", operator_id="op")
    final = (await money_execute({**state, "reports": checked}))["reports"][0]
    assert final.actions[0].status == "DONE"
    assert not any("Ждёт подтверждения" in point.text for point in final.client_points)


def test_edit_must_refer_to_requested_operations(store: Store):
    """Опечатка в правке иначе привела бы к исполнению полной суммы."""
    ops = [{"kind": "REFUND_GOODS", "target_id": "pl-2001-goods", "amount": 7990.0}]
    request_id = store.create_approval_request(ticket_id="t", wave=1, operations=ops, grounds=[])["request_id"]
    store.claim_request(request_id, "op", 15)
    for edited in ([], [{"kind": "REFUND_GOODS", "target_id": "typo", "amount": 100.0}]):
        with pytest.raises(ValueError):
            store.decide_request(request_id, decision="EDIT", operator_id="op", edited_operations=edited)


def test_amount_in_intro_is_checked():
    plan = plan_with(PAYMENT_REFUND="WITHDRAWN")
    response = ComposedResponse(mode="FINAL", intro="Мы вернули вам 9000 ₽.", sections=[], outro="")
    assert _validate_response(state_of(plan, []), response)
    report = report_of(plan["p1"], "RESOLVED")
    report.client_points = [ClientPoint(text="Возвращено 9000 ₽", source="t")]
    assert _validate_response(state_of(plan, [report]), response) == []


async def test_message_during_first_run_is_queued(store, tmp_path):
    """Второе сообщение во время первого запуска не запускает граф параллельно."""
    scenario = scenario_of(router_classify=[ask_client_output("Какой заказ?"), ask_client_output("Что случилось?")])
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        first = asyncio.create_task(engine.start_ticket("cust-anna", "Привет", ticket_id="t-busy", scenario=scenario))
        await asyncio.sleep(0)
        queued = await engine.respond("t-busy", "Заказ не пришёл", scenario=scenario)
        result = await first
    assert queued.responses == []
    assert [message.text for message in result.state["client_messages"]] == ["Привет", "Заказ не пришёл"]


def test_rejected_operation_is_not_executed_automatically(store: Store):
    """Оператор отказал: повторное предложение той же операции деньги не двигает."""
    store.insert_money_operation(
        ticket_id="t",
        wave=1,
        kind="REFUND_GOODS",
        target_id="pl-2002-goods",
        retry_key="t:REFUND_GOODS:pl-2002-goods",
        amount=Decimal("1500"),
        verdict_reason="AMOUNT_OVER_LIMIT",
        status="REJECTED_BY_OPERATOR",
    )
    store.conn.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = 'ord-2002'")
    op = ContourOp("REFUND_GOODS", "pl-2002-goods")
    result = apply_operations(store, ticket_id="t", customer_id="cust-boris", wave=2, operations=[op])
    assert result[0]["status"] == "SKIPPED"
    assert store.get_money_operations("t")[0]["status"] == "REJECTED_BY_OPERATOR"
    assert store.refunded_sum("pl-2002-goods") == 0


def test_orders_agent_has_no_money_operations():
    """OrdersAgent денег не готовит: его денежные действия отбрасываются, остальные целы."""
    plan = plan_with(ORDER_CANCEL="IN_PROGRESS")
    cancelled = ActionRecord(kind="CANCEL_ORDER", target_id="o", amount=None, status="DONE")
    refund = proposed("REFUND_GOODS", "pl").model_copy(update={"status": "DONE"})
    result = SpecialistResult(reports=[report_of(plan["p1"], "RESOLVED", actions=[cancelled, refund])])
    assert normalize_reports(result, [plan["p1"]], "ORDERS")[0].actions == [cancelled]
    state = state_of(plan)
    assert "предложи операции" not in build_task_text("ORDERS", [plan["p1"]], state)
    assert "предложи операции" in build_task_text("BILLING", [plan["p1"]], state)


def test_billing_report_keeps_order_facts():
    """Отчёт BILLING заменяет отчёт OrdersAgent, но его факты остаются в ответе клиенту."""
    plan = plan_with(ORDER_CANCEL="IN_PROGRESS")
    cancelled = ActionRecord(kind="CANCEL_ORDER", target_id="o", amount=None, status="DONE")
    orders = report_of(plan["p1"], "RESOLVED", actions=[cancelled])
    orders.client_points = [ClientPoint(text="Заказ отменён", source="o")]
    billing = report_of(plan["p1"], "RESOLVED", actions=[proposed("REFUND_GOODS", "pl")])
    billing.client_points = [ClientPoint(text="Оплачено 1500 ₽", source="pl")]
    merged = with_previous_report(billing, orders)
    assert [point.text for point in merged.client_points] == ["Заказ отменён", "Оплачено 1500 ₽"]
    assert [action.kind for action in merged.actions] == ["CANCEL_ORDER", "REFUND_GOODS"]
    assert with_previous_report(billing, None) == billing


def test_synth_dates_follow_build_day(tmp_path, monkeypatch):
    """База собирается относительно дня запуска и пересобирается на следующий день."""
    path = tmp_path / "synth.sqlite3"

    def last_charge(day: date) -> date:
        monkeypatch.setattr("db.seed._today", lambda: day)
        store = Store(build_synth_db(path))
        value = store.conn.execute("SELECT MAX(last_charge_at) FROM subscriptions").fetchone()[0]
        store.close()
        return date.fromisoformat(value[:10])

    assert (date(2027, 3, 1) - last_charge(date(2027, 3, 1))).days < 7
    assert (date(2027, 3, 9) - last_charge(date(2027, 3, 9))).days < 7


def test_only_last_subscription_payment_is_refundable(store: Store):
    """{#plus-refund}: возвращается последний платёж, а не любой прошлый."""
    store.conn.execute(
        "INSERT INTO payment_lines (line_id, customer_id, order_id, kind, amount, status, paid_at)"
        " VALUES ('pl-sub-old', 'cust-boris', NULL, 'subscription', 299, 'paid', '2026-01-01T10:00:00')"
    )
    ops = [ContourOp("REFUND_SUBSCRIPTION", "pl-sub-old"), ContourOp("REFUND_SUBSCRIPTION", "pl-sub-boris")]
    result = apply_operations(store, ticket_id="t", customer_id="cust-boris", wave=1, operations=ops)
    assert [row["status"] for row in result] == ["SKIPPED", "DONE"]
