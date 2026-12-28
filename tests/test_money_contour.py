"""Денежный контур: лимит на тикет, идемпотентность, правило «одни деньги
возвращаются один раз» и тест сборки (гарантии раздела 8, опыты §21)."""

from decimal import Decimal
from pathlib import Path

from agents.money_nodes import money_check
from agents.plan import build_plan
from agents.runtime import reset_store, set_store
from agents.schemas import (
    ActionRecord,
    Classification,
    ClassifyOutput,
    IntentItem,
    SpecialistReport,
)
from tools.money import ContourOp, apply_operations, ticket_limit_left

ROOT = Path(__file__).resolve().parents[1]


def classification_pay() -> ClassifyOutput:
    return ClassifyOutput(
        classification=Classification(
            intents=[IntentItem(intent="PAYMENT_REFUND", brief="вернуть деньги")],
            urgency="LOW",
            sentiment="NEUTRAL",
        ),
        route="EXECUTE_PLAN",
        reason="тест",
    )


def billing_report_with(actions: list[ActionRecord]) -> SpecialistReport:
    return SpecialistReport(
        plan_item_id="p1",
        status="RESOLVED",
        failure_kind=None,
        clarification_question=None,
        suggested_intent=None,
        new_intent=None,
        actions=actions,
        client_points=[],
        policy_refs=[],
    )


def two_lines_of_2500(store) -> tuple[str, str]:
    """Две строки платежей по 2500 ₽ одного клиента — для опыта «лимит на тикет»."""
    conn = store.conn
    conn.execute(
        "INSERT INTO payment_lines (line_id, customer_id, order_id, kind, amount, status, paid_at)"
        " VALUES ('pl-a-goods', 'cust-anna', 'ord-1001', 'goods', 2500, 'paid', '2026-12-01T10:00:00')"
    )
    conn.execute(
        "INSERT INTO payment_lines (line_id, customer_id, order_id, kind, amount, status, paid_at)"
        " VALUES ('pl-b-goods', 'cust-anna', 'ord-1001', 'goods', 2500, 'paid', '2026-12-01T10:00:00')"
    )
    return "pl-a-goods", "pl-b-goods"


def money_state(store, ticket_id: str, actions: list[ActionRecord]) -> dict:
    cls = classification_pay()
    plan = build_plan(cls)
    plan["p1"].status = "IN_PROGRESS"
    plan["p1"].wave = 1
    return {
        "ticket_id": ticket_id,
        "customer_id": "cust-anna",
        "plan": plan,
        "reports": [billing_report_with(actions)],
        "wave_index": 1,
        "counters": None,
        "status": "ACTIVE",
    }


async def test_money_check_ticket_limit_two_ops_of_2500(store):
    """§21: две операции по 2500 ₽ в одном тикете — первая исполняется
    сразу, вторая только после подтверждения."""
    line_a, line_b = two_lines_of_2500(store)
    token = set_store(store)
    try:
        state = money_state(
            store,
            "t-limit",
            [
                ActionRecord(kind="REFUND_GOODS", target_id=line_a, amount=Decimal("2500"), status="PROPOSED"),
                ActionRecord(kind="REFUND_GOODS", target_id=line_b, amount=Decimal("2500"), status="PROPOSED"),
            ],
        )
        result = await money_check(state, None)
    finally:
        reset_store(token)

    # В пределах лимита исполнено сразу (строка money_operations DONE);
    # сверхлимитная операция исполнится только после подтверждения — на этом
    # шаге она помечена AWAITING_APPROVAL в отчёте контура, а строка
    # money_operations появится в money_pause вместе с заявкой.
    ops = {row["kind"] + ":" + row["target_id"]: row for row in store.get_money_operations("t-limit")}
    assert ops[f"REFUND_GOODS:{line_a}"]["status"] == "DONE"
    assert f"REFUND_GOODS:{line_b}" not in ops
    contour_report = result["reports"][-1]
    statuses = {action.status for action in contour_report.actions}
    assert statuses == {"DONE", "AWAITING_APPROVAL"}


async def test_money_check_rerun_does_not_reexecute(store):
    """Повторный запуск money_check по исполненным операциям ничего не меняет
    (§21, перезапуск процесса во время паузы)."""
    line_a, _line_b = two_lines_of_2500(store)
    token = set_store(store)
    try:
        state = money_state(
            store,
            "t-re",
            [ActionRecord(kind="REFUND_GOODS", target_id=line_a, amount=Decimal("2500"), status="PROPOSED")],
        )
        await money_check(state, None)
        before = store.get_money_operations("t-re")
        # Узел выполняется с начала (повтор после сбоя) — PROPOSED больше нет
        await money_check(state, None)
        after = store.get_money_operations("t-re")
    finally:
        reset_store(token)
    assert len(before) == len(after) == 1
    assert after[0]["status"] == "DONE"


def test_apply_operations_idempotent_by_retry_key(store):
    """Ключ повтора «тикет:операция:объект»: повтор не создаёт второй эффект."""
    token = set_store(store)
    try:
        first = apply_operations(
            store,
            ticket_id="t-idem",
            customer_id="cust-anna",
            wave=1,
            operations=[ContourOp(kind="REFUND_GOODS", target_id="pl-1001-goods", amount=Decimal("1500"))],
        )
        second = apply_operations(
            store,
            ticket_id="t-idem",
            customer_id="cust-anna",
            wave=1,
            operations=[ContourOp(kind="REFUND_GOODS", target_id="pl-1001-goods", amount=Decimal("1500"))],
        )
    finally:
        reset_store(token)
    assert first[0]["status"] == "DONE"
    assert second[0]["status"] == "DONE" and second[0]["idempotent"]
    rows = store.get_money_operations("t-idem")
    assert len(rows) == 1


def test_available_amount_counts_refunds_from_any_ticket(store):
    """§21, правило «одни деньги возвращаются один раз»: два возврата одной
    строки из двух тикетов — исполнен один, второй SKIPPED."""
    store.conn.execute(
        "INSERT INTO payment_lines (line_id, customer_id, order_id, kind, amount, status, paid_at)"
        " VALUES ('pl-x-goods', 'cust-anna', 'ord-1001', 'goods', 249, 'paid', '2026-12-01T10:00:00')"
    )
    token = set_store(store)
    try:
        first = apply_operations(
            store,
            ticket_id="t-a",
            customer_id="cust-anna",
            wave=1,
            operations=[ContourOp(kind="REFUND_GOODS", target_id="pl-x-goods")],
        )
        # Другой тикет на ту же строку: вернуть уже нечего
        second = apply_operations(
            store,
            ticket_id="t-b",
            customer_id="cust-anna",
            wave=1,
            operations=[ContourOp(kind="REFUND_GOODS", target_id="pl-x-goods")],
        )
    finally:
        reset_store(token)
    assert first[0]["status"] == "DONE"
    assert second[0]["status"] == "SKIPPED" and second[0]["reason"] == "REPEAT_REFUND"
    assert store.get_payment_line("pl-x-goods")["status"] == "refunded"


def test_ticket_limit_counts_executed_operations(store):
    """Лимит — на тикет: исполненные операции тикета уменьшают остаток."""
    store.conn.execute(
        "INSERT INTO payment_lines (line_id, customer_id, order_id, kind, amount, status, paid_at)"
        " VALUES ('pl-y-goods', 'cust-anna', 'ord-1001', 'goods', 249, 'paid', '2026-12-01T10:00:00')"
    )
    token = set_store(store)
    try:
        assert ticket_limit_left(store, "t-fresh") == Decimal("3000")
        apply_operations(
            store,
            ticket_id="t-limit",
            customer_id="cust-anna",
            wave=1,
            operations=[
                ContourOp(kind="REFUND_GOODS", target_id="pl-1001-goods", amount=Decimal("1500")),
                ContourOp(kind="REFUND_GOODS", target_id="pl-y-goods"),
            ],
        )
        left = ticket_limit_left(store, "t-limit")
    finally:
        reset_store(token)
    # 3000 - 1500 - 249 = 1251
    assert left == Decimal("1251")


def test_assembly_billing_has_no_money_tool():
    """Тест сборки (раздел 8): у BillingAgent нет денежного инструмента;
    apply_operations вызывается только из узлов денежного контура."""
    from tools.billing import BILLING_TOOLS

    names = {tool.name for tool in BILLING_TOOLS}
    assert names == {"get_payment_lines", "get_subscription", "preview_money_operation"}

    # apply_operations в src не упоминается вне денежного контура и его модуля
    offenders = []
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "apply_operations" in text:
            rel = path.relative_to(ROOT / "src")
            if not str(rel).startswith(("tools/money.py", "agents/money_nodes.py", "tools/__init__.py")):
                offenders.append(str(rel))
    assert offenders == []
