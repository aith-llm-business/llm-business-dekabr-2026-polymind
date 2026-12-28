"""Тесты decision_gate (раздел 7): четыре правила, проверка до правил,
бюджеты, перенаправления MISROUTED. Чистое ядро decide() без модели."""

from agents.decision_gate import decide, has_awaiting_approval
from agents.schemas import (
    ActionRecord,
    Classification,
    ClassifyOutput,
    Counters,
    IntentItem,
    PlanItem,
    SpecialistReport,
)
from agents.state import TicketState


def plan_with(**statuses) -> dict[str, PlanItem]:
    """План с пунктами p1.. по статической таблице; статусы задаются по интентам."""
    from agents.plan import build_plan

    intents = list(statuses)
    classification = ClassifyOutput(
        classification=Classification(
            intents=[IntentItem(intent=intent, brief="спрашивает") for intent in intents],
            urgency="LOW",
            sentiment="NEUTRAL",
        ),
        route="EXECUTE_PLAN",
        reason="тест",
    )
    plan = build_plan(classification)
    for intent, status in statuses.items():
        for item in plan.values():
            if item.intent.intent == intent:
                item.status = status
    return plan


def report_of(item: PlanItem, status: str, *, failure_kind: str | None = None, **extra) -> SpecialistReport:
    return SpecialistReport(
        plan_item_id=item.id,
        status=status,  # type: ignore[arg-type]
        failure_kind=failure_kind,
        clarification_question=extra.get("question"),
        suggested_intent=extra.get("suggested_intent"),
        new_intent=None,
        actions=extra.get("actions", []),
        client_points=[],
        policy_refs=[],
    )


def state_of(plan, reports=None, counters=None, wave=0) -> TicketState:
    return TicketState(
        ticket_id="t-1",
        customer_id="c-1",
        plan=plan,
        reports=reports or [],
        counters=counters or Counters(ask_client_rounds=0),
        wave_index=wave,
        status="ACTIVE",
    )


def test_first_wave_from_empty_reports():
    """Ребро роутера EXECUTE_PLAN ведёт в decision_gate с пустыми отчётами:
    формируется первая неденежная волна."""
    plan = plan_with(ORDER_STATUS="PENDING", PRODUCT_QUESTION="PENDING")
    result = decide(state_of(plan, []))
    assert result["next_step"].action == "wave"
    assert result["wave_index"] == 1
    assert all(item.status == "IN_PROGRESS" for item in result["plan"].values())
    assert result["plan"]["p1"].wave == 1


def test_money_wave_after_nonmoney_done():
    """Неденежные закрыты, есть денежные → денежная волна BillingAgent."""
    plan = plan_with(ORDER_RETURN="PENDING")
    plan["p1"].status = "RESOLVED"
    result = decide(state_of(plan, []))
    assert result["next_step"].action == "billing"


def test_final_when_plan_exhausted():
    plan = plan_with(PAYMENT_REFUND="PENDING")
    plan["p1"].status = "RESOLVED"
    # Денежная часть закрыта контуром: операция исполнена
    report = report_of(
        plan["p1"],
        "RESOLVED",
        actions=[ActionRecord(kind="REFUND_GOODS", target_id="pl-1", amount=1500, status="DONE")],
    )
    result = decide(state_of(plan, [report]))
    assert result["next_step"].action == "composer"
    assert result["next_step"].mode == "FINAL"


def test_rule1_clarification_composer_question():
    plan = plan_with(ORDER_STATUS="PENDING")
    item = plan["p1"]
    item.status = "IN_PROGRESS"
    item.wave = 1
    result = decide(state_of(plan, [report_of(item, "NEEDS_CLARIFICATION", question="Какой заказ?")], wave=1))
    assert result["next_step"].action == "composer"
    assert result["next_step"].mode == "QUESTION"
    assert result["status"] == "WAITING_CLIENT"
    assert result["counters"].ask_client_rounds == 1


def test_rule1_budget_exhausted_escalates():
    plan = plan_with(ORDER_STATUS="PENDING")
    item = plan["p1"]
    item.status = "IN_PROGRESS"
    item.wave = 1
    counters = Counters(ask_client_rounds=2)
    result = decide(state_of(plan, [report_of(item, "NEEDS_CLARIFICATION")], counters=counters, wave=1))
    assert result["next_step"].action == "escalation"
    assert result["next_step"].escalation_reason == "BUDGET_EXCEEDED"


def test_rule2_failed_policy_forbidden_escalates():
    plan = plan_with(ORDER_CANCEL="PENDING")
    item = plan["p1"]
    item.status = "IN_PROGRESS"
    item.wave = 1
    result = decide(state_of(plan, [report_of(item, "FAILED", failure_kind="POLICY_FORBIDDEN")]))
    assert result["next_step"].action == "escalation"
    assert result["next_step"].escalation_reason == "POLICY_FORBIDDEN"


def test_rule2_missing_report_escalates():
    """Отсутствие отчёта — сбой правила 2, а не уточнение."""
    plan = plan_with(ORDER_STATUS="PENDING")
    item = plan["p1"]
    item.status = "IN_PROGRESS"
    item.wave = 1
    result = decide(state_of(plan, [], wave=1))
    assert result["next_step"].action == "escalation"


def test_rule3_misrouted_reroute_once():
    plan = plan_with(ORDER_STATUS="PENDING")
    item = plan["p1"]
    item.status = "IN_PROGRESS"
    item.wave = 1
    suggested = IntentItem(intent="PRODUCT_QUESTION", brief="вопрос о правилах")
    result = decide(state_of(plan, [report_of(item, "MISROUTED", suggested_intent=suggested)]))
    rerouted = result["plan"]["p1"]
    assert result["next_step"].action == "wave"
    assert rerouted.intent.intent == "PRODUCT_QUESTION"
    assert rerouted.specialist == "PRODUCT_EXPERT"
    assert rerouted.reroutes == 1
    assert rerouted.source == "reroute"
    # Пункт запускается следующей волной: IN_PROGRESS с номером волны
    assert rerouted.status == "IN_PROGRESS"
    assert rerouted.wave == 1
    assert result["wave_index"] == 1


def test_rule3_second_misrouted_escalates():
    plan = plan_with(ORDER_STATUS="PENDING")
    item = plan["p1"]
    item.status = "IN_PROGRESS"
    item.wave = 1
    item.reroutes = 1
    suggested = IntentItem(intent="PRODUCT_QUESTION", brief="снова мимо")
    result = decide(state_of(plan, [report_of(item, "MISROUTED", suggested_intent=suggested)]))
    assert result["next_step"].action == "escalation"


def test_awaiting_approval_beats_other_rules():
    """Проверка до правил: AWAITING_APPROVAL → composer WAITING_APPROVAL,
    даже если соседний пункт той же волны просит уточнение."""
    plan = plan_with(ORDER_RETURN="PENDING", PRODUCT_QUESTION="PENDING")
    p1 = plan["p1"]
    p1.status = "IN_PROGRESS"
    p1.wave = 1
    p2 = plan["p2"]
    p2.status = "IN_PROGRESS"
    p2.wave = 1
    money_report = report_of(
        p1,
        "RESOLVED",
        actions=[ActionRecord(kind="REFUND_GOODS", target_id="pl-1", amount=7990, status="AWAITING_APPROVAL")],
    )
    clarify_report = report_of(p2, "NEEDS_CLARIFICATION", question="Что уточнить?")
    result = decide(state_of(plan, [money_report, clarify_report]))
    assert result["next_step"].action == "composer"
    assert result["next_step"].mode == "WAITING_APPROVAL"


def test_has_awaiting_approval_only_for_money_items():
    plan = plan_with(ORDER_STATUS="PENDING")
    item = plan["p1"]
    report = report_of(
        item,
        "RESOLVED",
        actions=[ActionRecord(kind="REGISTER_CLAIM", target_id="ord-1", amount=None, status="AWAITING_APPROVAL")],
    )
    # Неденежный пункт с «ожидающим» действием не триггерит паузу денег
    assert not has_awaiting_approval(plan, [report])
