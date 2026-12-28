"""Регрессии ревью PR 4: отозванный возврат, пустая денежная волна, журнал
денег, доверие к статусам модели, суммы в тексте, очередь сообщений на паузе,
решение не владельцем заявки, контекст повторной классификации."""

from decimal import Decimal

import pytest

from agents.composer import _validate_response
from agents.decision_gate import decide
from agents.engine import SupportEngine
from agents.plan import merge_plan
from agents.router import _build_messages
from agents.schemas import (
    ActionRecord,
    ClientMessage,
    ClientPoint,
    ComposedResponse,
    Counters,
    CuratorOutput,
    IntentItem,
    ResponseSection,
    SpecialistResult,
)
from agents.specialists.base import normalize_reports
from db.store import Store
from tests.conftest import scenario_of
from tests.test_ask_client import ask_client_output
from tests.test_decision_gate import plan_with, report_of, state_of
from tests.test_smoke_multi_intent import (
    MULTI_OUTPUT,
    billing_script,
    composer_waiting,
    orders_script,
    product_script,
)
from tools.money import ContourOp, apply_operations


def test_withdrawn_refund_does_not_start_money_wave():
    """Клиент отозвал возврат: денежная волна по пункту не запускается."""
    plan = plan_with(PAYMENT_REFUND="WITHDRAWN", ORDER_STATUS="RESOLVED")
    result = decide(state_of(plan, [report_of(plan["p2"], "RESOLVED")]))
    assert (result["next_step"].action, result["next_step"].mode) == ("composer", "FINAL")


def test_billing_without_operations_finishes_plan():
    """BillingAgent ответил «возвращать нечего»: план исчерпан, волна не повторяется."""
    plan = plan_with(PAYMENT_REFUND="PENDING")
    first = decide(state_of(plan))
    assert first["next_step"].action == "billing"
    state = state_of(first["plan"], [report_of(first["plan"]["p1"], "RESOLVED")], wave=first["wave_index"])
    state["next_step"] = first["next_step"]
    second = decide(state)
    assert (second["next_step"].action, second["next_step"].mode) == ("composer", "FINAL")


def test_skipped_operation_executed_later_is_journaled(store: Store):
    """Операция пропущена по предусловию, потом условие выполнено: исполнение
    пишется в журнал, второй тикет те же деньги не вернёт."""
    op = ContourOp(kind="COMPENSATE_DELIVERY", target_id="pl-2003-delivery")
    common = {"customer_id": "cust-boris", "wave": 1, "operations": [op]}
    assert apply_operations(store, ticket_id="t-a", **common)[0]["status"] == "SKIPPED"
    store.register_delivery_claim("t-a", "ord-2003", "lost_parcel")
    assert apply_operations(store, ticket_id="t-a", **common)[0]["status"] == "DONE"
    assert store.get_money_operations("t-a")[0]["status"] == "DONE"
    assert store.refunded_sum("pl-2003-delivery") == Decimal("249")
    assert apply_operations(store, ticket_id="t-b", **common)[0]["status"] == "SKIPPED"


@pytest.mark.parametrize("claimed_status", ["DONE", "AWAITING_APPROVAL"])
def test_model_cannot_declare_money_operation_done(claimed_status: str):
    """Модель написала «возврат исполнен»: для денежного контура это только предложение."""
    plan = plan_with(PAYMENT_REFUND="IN_PROGRESS")
    action = ActionRecord(kind="REFUND_GOODS", target_id="pl", amount=Decimal("100"), status=claimed_status)
    result = SpecialistResult(reports=[report_of(plan["p1"], "RESOLVED", actions=[action])])
    assert normalize_reports(result, [plan["p1"]])[0].actions[0].status == "PROPOSED"


def test_unknown_money_kind_goes_to_human():
    """Неизвестный вид предложенной операции не роняет граф, а ведёт к эскалации."""
    plan = plan_with(PAYMENT_REFUND="IN_PROGRESS")
    action = ActionRecord(kind="REFUND", target_id="pl-1001-goods", amount=Decimal("100"), status="PROPOSED")
    result = SpecialistResult(reports=[report_of(plan["p1"], "RESOLVED", actions=[action])])
    assert normalize_reports(result, [plan["p1"]])[0].status == "FAILED"


@pytest.mark.parametrize("text", ["3\u00a0000 ₽", "3 000 ₽", "3000,00 ₽", "3000.00 руб."])
def test_amount_formats_accepted(text: str):
    """Неразрывный пробел и копейки в сумме не роняют проверку и не дают ложных замечаний."""
    plan = plan_with(PAYMENT_REFUND="RESOLVED")
    report = report_of(plan["p1"], "RESOLVED")
    report.client_points = [ClientPoint(text="Возвращено 3000 ₽", source="t")]
    response = ComposedResponse(
        mode="FINAL", intro="", sections=[ResponseSection(plan_item_id="p1", text=f"Вернули {text}")], outro=""
    )
    assert _validate_response(state_of(plan, [report]), response) == []


async def test_message_before_pause_is_not_lost(store, tmp_path):
    """Сообщение пришло во время запуска, который закончился паузой: оно
    остаётся в очереди до решения оператора."""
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
        store.inbox_put("t-queue", "Ещё вопрос")
        result = await engine.start_ticket("cust-boris", "Заказ не пришёл", ticket_id="t-queue", scenario=scenario)
        assert result.status == "INTERRUPTED"
    assert store.conn.execute("SELECT COUNT(*) FROM ticket_inbox WHERE consumed = 0").fetchone()[0] == 1


async def test_router_question_reaches_client(store, tmp_path):
    """Вопрос роутера идёт мимо композера, но в ответах запуска он есть."""
    scenario = scenario_of(router_classify=[ask_client_output("Уточните номер заказа")])
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        result = await engine.start_ticket("cust-anna", "Что-то с заказом", scenario=scenario)
    assert result.last_response == "Уточните номер заказа"


def make_request(store: Store) -> str:
    ops = [{"kind": "REFUND_GOODS", "target_id": "pl-2001-goods", "amount": 7990.0}]
    return store.create_approval_request(ticket_id="t-req", wave=1, operations=ops, grounds=[])["request_id"]


def test_only_claim_owner_decides_once(store: Store):
    """Решает только владелец claim и только один раз (раздел 12)."""
    request_id = make_request(store)
    with pytest.raises(ValueError):
        store.decide_request(request_id, decision="APPROVE", operator_id="op-1")
    store.claim_request(request_id, "op-1", 15)
    with pytest.raises(ValueError):
        store.decide_request(request_id, decision="APPROVE", operator_id="op-2")
    store.decide_request(request_id, decision="REJECT", operator_id="op-1")
    with pytest.raises(ValueError):
        store.decide_request(request_id, decision="APPROVE", operator_id="op-1")
    assert store.get_approval_request(request_id)["status"] == "REJECTED"


def test_edit_amount_must_be_positive(store: Store):
    """Отрицательная правка увеличила бы остаток лимита тикета."""
    request_id = make_request(store)
    store.claim_request(request_id, "op-1", 15)
    edited = [{"kind": "REFUND_GOODS", "target_id": "pl-2001-goods", "amount": -100.0}]
    with pytest.raises(ValueError):
        store.decide_request(request_id, decision="EDIT", operator_id="op-1", edited_operations=edited)


def test_followup_classification_sees_dialog():
    """Ответ «12345» без истории диалога классифицировать нельзя: прежние темы
    ушли бы в WITHDRAWN."""
    state = state_of(plan_with(DELIVERY_ISSUE="NEEDS_CLARIFICATION"), counters=Counters(classified_messages=1))
    state["client_messages"] = [ClientMessage(text="Посылка не пришла"), ClientMessage(text="12345")]
    state["classification"] = ask_client_output("Какой номер заказа?")
    prompt = _build_messages(state, ["12345"])[-1].content
    assert "Посылка не пришла" in prompt and "Какой номер заказа?" in prompt and "DELIVERY_ISSUE" in prompt


def test_merge_keeps_two_items_of_same_intent():
    """Два возврата по разным заказам: слияние не склеивает их в один пункт."""
    output = ask_client_output("")
    intents = [IntentItem(intent="ORDER_RETURN", brief="", entities={"order_id": order}) for order in ("1", "2")]
    output.classification.intents = intents
    plan = plan_with(ORDER_RETURN="PENDING")
    plan["p1"].intent = intents[0]
    plan["p2"] = plan["p1"].model_copy(update={"id": "p2", "intent": intents[1]})
    merged, _ = merge_plan(plan, output, {})
    assert [item.intent.entities["order_id"] for item in merged.values()] == ["1", "2"]
