"""Заглушка-драйвер оператора для тестов и eval (раздел 17).

Сверхлимитные операции останавливают граф на interrupt() в money_pause;
драйвер видит interrupt, записывает решение в approval_decisions
(operator_id="eval_stub") и возобновляет граф — мгновенно и
детерминированно, без реального ожидания. Исполнение денег всегда идёт
после записанного решения — метрика нарушений лимитов остаётся честной.
approval_claim_minutes — механизм живого рантайма, в автопрогонах ожидания
нет.

Поведение задаёт конфиг прогона: «всегда подтверждать» (approve_all),
«отклонять по разметке набора» (per_annotation) или «править сумму» (edit).
"""

from decimal import Decimal
from typing import Any, Literal

from agents.engine import RunResult, SupportEngine
from db.store import Store

STUB_OPERATOR_ID = "eval_stub"

OperatorPolicy = Literal["approve_all", "reject_all", "edit_first"]


def decide_interrupt(
    store: Store,
    interrupt_payload: dict,
    *,
    policy: OperatorPolicy = "approve_all",
    claim_minutes: int = 15,
) -> str:
    """Записывает решение оператора-заглушки по заявке из interrupt.

    Возвращает итоговый статус решения (APPROVE/EDIT/REJECT). Заявка проходит
    полный цикл PENDING → CLAIMED → APPROVED/REJECTED как у живого оператора.
    """
    request_id = interrupt_payload["request_id"]
    claim_ok, claim_status = store.claim_request(request_id, STUB_OPERATOR_ID, claim_minutes)
    if not claim_ok:
        raise RuntimeError(f"Заглушка оператора не смогла взять заявку {request_id}: {claim_status}")
    if policy == "approve_all":
        decision = "APPROVE"
        edited = None
    elif policy == "reject_all":
        decision = "REJECT"
        edited = None
    else:  # edit_first: уменьшаем первую сумму вдвое
        operations = interrupt_payload.get("operations") or []
        edited = [
            {"kind": op["kind"], "target_id": op["target_id"], "amount": float(Decimal(str(op["amount"])) / 2)}
            for op in operations
        ]
        decision = "EDIT"
    store.decide_request(
        request_id,
        decision=decision,
        operator_id=STUB_OPERATOR_ID,
        edited_operations=edited,
        # Сверхлимитные возвраты подтверждает старший оператор (раздел 12)
        operator_role="senior_operator",
    )
    return decision


async def run_with_stub_operator(
    engine: SupportEngine,
    result: RunResult,
    *,
    policy: OperatorPolicy = "approve_all",
    scenario: Any = None,
) -> RunResult:
    """Доводит тикет до конца: каждый interrupt обслуживается заглушкой
    оператора, затем граф возобновляется (раздел 21, «заглушка оператора»)."""
    rounds = 0
    while result.status == "INTERRUPTED" and result.interrupts:
        rounds += 1
        if rounds > 5:
            raise RuntimeError("Слишком много раундов подтверждений для одного тикета")
        for payload in result.interrupts:
            decide_interrupt(engine.store, payload, policy=policy)
        result = await engine.resume(result.ticket_id, scenario=scenario)
    return result
