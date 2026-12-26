"""Тесты ResponseComposer (раздел 9) и EscalationAgent (раздел 10):
проверка текста кодом, повтор и шаблонный ответ, уведомление без сумм."""

from agents.composer import _validate_response, template_response
from agents.escalation import append_resolved_points, sanitize_notice
from agents.plan import build_plan
from agents.schemas import (
    Classification,
    ClassifyOutput,
    ClientPoint,
    ComposedResponse,
    IntentItem,
    ResponseSection,
    SpecialistReport,
)


def classification_of(*intents: str) -> ClassifyOutput:
    return ClassifyOutput(
        classification=Classification(
            intents=[IntentItem(intent=intent, brief="спрашивает") for intent in intents],
            urgency="LOW",
            sentiment="NEUTRAL",
        ),
        route="EXECUTE_PLAN",
        reason="тест",
    )


def report_of(item_id: str, status: str, points=(), actions=(), question=None) -> SpecialistReport:
    return SpecialistReport(
        plan_item_id=item_id,
        status=status,  # type: ignore[arg-type]
        failure_kind=None,
        clarification_question=question,
        suggested_intent=None,
        new_intent=None,
        actions=list(actions),
        client_points=[ClientPoint(text=text, source="test") for text in points],
        policy_refs=[],
    )


def state_with(plan_intents, reports, *, statuses=None):
    cls = classification_of(*plan_intents)
    plan = build_plan(cls)
    # Статусы пунктов после переноса отчётов decision_gate (раздел 7)
    for item_id, status in (statuses or {}).items():
        plan[item_id].status = status
    return {"plan": plan, "classification": cls, "reports": list(reports)}


def test_sections_must_cover_resolved_items():
    state = state_with(
        ["ORDER_STATUS"],
        [report_of("p1", "RESOLVED", points=("Заказ доставлен",))],
        statuses={"p1": "RESOLVED"},
    )
    response = ComposedResponse(mode="FINAL", intro="и", sections=[], outro="о")
    remarks = _validate_response(state, response)
    assert any("нет секции по пункту p1" in remark for remark in remarks)


def test_amount_must_come_from_client_points():
    state = state_with(
        ["ORDER_RETURN"],
        [report_of("p1", "RESOLVED", points=("Возврат 1500 ₽ по заказу",))],
        statuses={"p1": "RESOLVED"},
    )
    good = ComposedResponse(
        mode="FINAL", intro="и", sections=[ResponseSection(plan_item_id="p1", text="Вернём 1500 ₽.")], outro="о"
    )
    assert _validate_response(state, good) == []
    bad = ComposedResponse(
        mode="FINAL", intro="и", sections=[ResponseSection(plan_item_id="p1", text="Вернём 9999 ₽.")], outro="о"
    )
    remarks = _validate_response(state, bad)
    assert any("9999" in remark for remark in remarks)


def test_other_intent_requires_section_without_item():
    state = state_with(["ORDER_STATUS", "OTHER"], [report_of("p1", "RESOLVED")], statuses={"p1": "RESOLVED"})
    response = ComposedResponse(
        mode="FINAL",
        intro="и",
        sections=[ResponseSection(plan_item_id="p1", text="Готово.")],
        outro="о",
    )
    remarks = _validate_response(state, response)
    assert any("вне компетенции" in remark for remark in remarks)


def test_withdrawn_item_must_not_have_section():
    state = state_with(["ORDER_STATUS"], [report_of("p1", "RESOLVED")])
    state["plan"]["p1"].status = "WITHDRAWN"
    response = ComposedResponse(
        mode="FINAL", intro="и", sections=[ResponseSection(plan_item_id="p1", text="Готово.")], outro="о"
    )
    remarks = _validate_response(state, response)
    assert any("WITHDRAWN" in remark for remark in remarks)


def test_question_mode_requires_specialist_question():
    state = state_with(
        ["ORDER_STATUS"],
        [report_of("p1", "NEEDS_CLARIFICATION", question="Какой заказ потерялся?")],
        statuses={"p1": "NEEDS_CLARIFICATION"},
    )
    response = ComposedResponse(mode="QUESTION", intro="и", sections=[], outro="о")
    remarks = _validate_response(state, response)
    assert any("вопрос специалиста не вошёл" in remark for remark in remarks)


def test_template_response_covers_points():
    state = state_with(
        ["ORDER_STATUS", "OTHER"],
        [report_of("p1", "RESOLVED", points=("Заказ доставлен 03.12.2026",))],
        statuses={"p1": "RESOLVED"},
    )
    response = template_response(state, "FINAL")
    assert response.mode == "FINAL"
    assert {section.plan_item_id for section in response.sections} == {"p1", None}
    assert "03.12.2026" in response.sections[0].text
    assert _validate_response(state, response) == []


def test_sanitize_notice_replaces_amounts_and_dates():
    clean = sanitize_notice("Передаём обращение специалисту, он ответит вам.")
    assert clean.startswith("Передаём")
    with_amount = sanitize_notice("Вернём 7990 ₽ после проверки, ответ до 01.02.")
    assert "7990" not in with_amount and "7990 ₽" not in with_amount
    assert "Ваше обращение передано" in with_amount


def test_escalation_notice_appends_resolved_points():
    state = state_with(
        ["ORDER_STATUS", "SUBSCRIPTION_MANAGE"],
        [
            report_of("p1", "RESOLVED", points=("Заказ доставлен",)),
            report_of("p2", "FAILED"),
        ],
        statuses={"p1": "RESOLVED", "p2": "FAILED"},
    )
    notice = append_resolved_points(state, "Обращение передано старшему оператору.")
    assert "Обращение передано" in notice
    assert "Заказ доставлен" in notice
