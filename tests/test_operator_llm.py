"""LLM-оператор (разделы 12, 14, 17): решение заявки принимает модель роли
operator_senior — старший оператор назначается сильнее базовой роли. Вызов
журналируется в llm_calls; запись в approval_decisions делает драйвер.
Без очереди оператора в сценарии работает детерминированная политика."""

from decimal import Decimal

from agents.llm_stubs import RoleScript
from agents.operator_stub import LLM_OPERATOR_ID, STUB_OPERATOR_ID, run_with_stub_operator
from agents.schemas import CuratorOutput, OperationEdit, OperatorDecision
from tests.conftest import scenario_of
from tests.test_approval_flow import composer_final_after_approval, start_paused_ticket


def resume_scenario(decision: OperatorDecision) -> RoleScript:
    return scenario_of(
        operator_senior=[decision],
        composer=composer_final_after_approval(),
        curator=[CuratorOutput(facts=[])],
    )


async def test_llm_operator_approves(store, tmp_path):
    """APPROVE от LLM-оператора: деньги исполняются, аудит — от старшего оператора."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        final = await run_with_stub_operator(
            engine, result, scenario=resume_scenario(OperatorDecision(decision="APPROVE", comment="Основания верны"))
        )
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED", final.state.get("next_step")
    request = store.latest_approval_request(final.ticket_id)
    assert request["status"] == "APPROVED"
    decision_row = store.get_decisions(request["request_id"])[-1]
    assert decision_row["operator_id"] == LLM_OPERATOR_ID
    assert decision_row["operator_role"] == "senior_operator"
    assert decision_row["decision"] == "APPROVE"
    ops = {row["kind"]: row for row in store.get_money_operations(final.ticket_id)}
    assert ops["REFUND_GOODS"]["status"] == "DONE"
    assert Decimal(str(ops["REFUND_GOODS"]["amount"])) == Decimal("7990")
    # Вызов LLM-оператора в сквозном журнале
    operator_calls = [row for row in store.get_llm_calls(final.ticket_id) if row["node"] == "operator_senior"]
    assert len(operator_calls) == 1 and operator_calls[0]["valid"] == 1


async def test_llm_operator_rejects(store, tmp_path):
    """REJECT от LLM-оператора: операция не исполняется, товар не возвращался."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        final = await run_with_stub_operator(
            engine,
            result,
            scenario=resume_scenario(OperatorDecision(decision="REJECT", comment="Нужна проверка")),
        )
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED", final.state.get("next_step")
    ops = {row["kind"]: row for row in store.get_money_operations(final.ticket_id)}
    assert ops["REFUND_GOODS"]["status"] == "REJECTED_BY_OPERATOR"
    assert store.get_payment_line("pl-2001-goods")["status"] == "paid"
    request = store.latest_approval_request(final.ticket_id)
    assert request["status"] == "REJECTED"


async def test_llm_operator_edits_amount(store, tmp_path):
    """EDIT от LLM-оператора: исполнение по уменьшенной сумме."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        final = await run_with_stub_operator(
            engine,
            result,
            scenario=resume_scenario(
                OperatorDecision(
                    decision="EDIT",
                    edited_operations=[
                        OperationEdit(kind="REFUND_GOODS", target_id="pl-2001-goods", amount=Decimal("3995"))
                    ],
                    comment="Подтверждаю половину суммы до результатов проверки",
                )
            ),
        )
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED", final.state.get("next_step")
    ops = {row["kind"]: row for row in store.get_money_operations(final.ticket_id)}
    assert ops["REFUND_GOODS"]["status"] == "DONE"
    assert Decimal(str(ops["REFUND_GOODS"]["amount"])) == Decimal("3995")


async def test_fallback_without_operator_queue(store, tmp_path):
    """Нет очереди operator_senior — детерминированная политика раздела 17,
    вызова LLM-оператора в журнале нет."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        resume = scenario_of(composer=composer_final_after_approval(), curator=[CuratorOutput(facts=[])])
        final = await run_with_stub_operator(engine, result, policy="reject_all", scenario=resume)
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED"
    request = store.latest_approval_request(final.ticket_id)
    assert store.get_decisions(request["request_id"])[-1]["operator_id"] == STUB_OPERATOR_ID
    assert not [row for row in store.get_llm_calls(final.ticket_id) if row["node"] == "operator_senior"]


async def test_invalid_operator_output_falls_back(store, tmp_path):
    """Нераспознанный выход оператора — решение принимает политика,
    в llm_calls остаётся строка с valid=0."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        resume = scenario_of(
            operator_senior=[CuratorOutput(facts=[])],  # не OperatorDecision — выход не распознан
            composer=composer_final_after_approval(),
            curator=[CuratorOutput(facts=[])],
        )
        final = await run_with_stub_operator(engine, result, policy="approve_all", scenario=resume)
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED"
    request = store.latest_approval_request(final.ticket_id)
    assert request["status"] == "APPROVED"  # политика approve_all после сбоя оператора
    assert store.get_decisions(request["request_id"])[-1]["operator_id"] == STUB_OPERATOR_ID
    operator_calls = [row for row in store.get_llm_calls(final.ticket_id) if row["node"] == "operator_senior"]
    assert len(operator_calls) >= 1 and operator_calls[0]["valid"] == 0
    assert operator_calls[0]["error"]
