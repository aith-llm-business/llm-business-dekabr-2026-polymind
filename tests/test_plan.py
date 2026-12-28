"""Тесты плана и волн (разделы 4 и 5): сборка плана, правила слияния,
признаки волн."""

from agents.plan import (
    build_plan,
    has_money_wave,
    latest_reports,
    merge_plan,
    money_part_pending,
    pending_specialist_wave,
)
from agents.schemas import (
    ActionRecord,
    Classification,
    ClassifyOutput,
    IntentItem,
    SpecialistReport,
)


def classification_of(*intents: str) -> ClassifyOutput:
    return ClassifyOutput(
        classification=Classification(
            intents=[IntentItem(intent=intent, brief="клиент спрашивает") for intent in intents],
            urgency="LOW",
            sentiment="NEUTRAL",
        ),
        route="EXECUTE_PLAN",
        reason="тест",
    )


def test_build_plan_maps_intents_to_parts():
    plan = build_plan(classification_of("ORDER_STATUS", "PAYMENT_REFUND", "PRODUCT_QUESTION", "OTHER"))
    # OTHER пункта не порождает
    assert len(plan) == 3
    assert plan["p1"].specialist == "ORDERS" and plan["p1"].money is False
    assert plan["p2"].specialist is None and plan["p2"].money is True
    assert plan["p3"].specialist == "PRODUCT_EXPERT" and plan["p3"].money is False
    assert all(item.status == "PENDING" for item in plan.values())


def test_merge_new_intent_added_resolved_kept():
    plan = build_plan(classification_of("ORDER_STATUS", "SUBSCRIPTION_MANAGE"))
    # ORDER_STATUS решён
    plan["p1"].status = "RESOLVED"
    merged, notes = merge_plan(plan, classification_of("ORDER_STATUS", "ORDER_CANCEL"), {})
    by_intent = {item.intent.intent: item for item in merged.values()}
    # Решённое не переоткрывается
    assert by_intent["ORDER_STATUS"].status == "RESOLVED"
    # Новый интент → пункт PENDING
    assert by_intent["ORDER_CANCEL"].status == "PENDING"
    # Исчезнувший интент без сделанного → WITHDRAWN
    assert by_intent["SUBSCRIPTION_MANAGE"].status == "WITHDRAWN"


def test_merge_needs_clarification_returns_to_pending():
    plan = build_plan(classification_of("DELIVERY_ISSUE"))
    plan["p1"].status = "NEEDS_CLARIFICATION"
    merged, _notes = merge_plan(plan, classification_of("DELIVERY_ISSUE"), {})
    assert merged["p1"].status == "PENDING"


def test_merge_withdrawn_intent_kept_when_action_done():
    plan = build_plan(classification_of("ORDER_CANCEL"))
    plan["p1"].status = "RESOLVED"
    reports = [
        SpecialistReport(
            plan_item_id="p1",
            status="RESOLVED",
            failure_kind=None,
            clarification_question=None,
            suggested_intent=None,
            new_intent=None,
            actions=[ActionRecord(kind="CANCEL_ORDER", target_id="ord-2002", amount=None, status="DONE")],
            client_points=[],
            policy_refs=[],
        )
    ]
    actual = latest_reports(reports)
    # Новая классификация содержит только OTHER — прежний интент исчез
    merged, notes = merge_plan(plan, classification_of("OTHER"), actual)
    # Интент исчез, но действие уже выполнено — оставлен как есть
    assert merged["p1"].status == "RESOLVED"
    assert any("исполнены" in note for note in notes)


def test_money_wave_detection():
    plan = build_plan(classification_of("ORDER_STATUS", "ORDER_RETURN"))
    # Нет денежных отчётов → денежная волна нужна
    assert has_money_wave(plan, [])
    # ORDERS закрыл неденежную часть ORDER_RETURN; деньги ещё не готовились
    plan["p2"].status = "RESOLVED"
    assert has_money_wave(plan, [])
    # Денежная часть закрыта (операции исполнены контуром)
    report = SpecialistReport(
        plan_item_id="p2",
        status="RESOLVED",
        failure_kind=None,
        clarification_question=None,
        suggested_intent=None,
        new_intent=None,
        actions=[ActionRecord(kind="REFUND_GOODS", target_id="pl-1", amount=1500, status="DONE")],
        client_points=[],
        policy_refs=[],
    )
    assert not money_part_pending(plan["p2"], report)
    assert not has_money_wave(plan, [report])


def test_specialist_fan_one_send_per_specialist():
    plan = build_plan(classification_of("ORDER_STATUS", "PRODUCT_QUESTION", "PAYMENT_REFUND"))
    fan = pending_specialist_wave(plan)
    assert set(fan) == {"ORDERS", "PRODUCT_EXPERT"}
    assert [item.id for item in fan["ORDERS"]] == ["p1"]
    # Денежный пункт без специалиста в веер не попадает
    assert "p3" not in {item.id for items in fan.values() for item in items}
