"""Заглушка-драйвер оператора для тестов и eval (раздел 17).

Сверхлимитные операции останавливают граф на interrupt() в money_pause;
драйвер видит interrupt, записывает решение в approval_decisions и
возобновляет граф — без реального ожидания. Исполнение денег всегда идёт
после записанного решения — метрика нарушений лимитов остаётся честной.
approval_claim_minutes — механизм живого рантайма, в автопрогонах ожидания
нет.

Решение принимает LLM-оператор (раздел 12): старший оператор — модель
сильнее базовой роли оператора (config/models.yaml: operator_senior >
operator). Заявка (операции, суммы, основания) подаётся модели на вход,
выход — OperatorDecision; запись в approval_decisions делает код драйвера,
модель к таблицам доступа не имеет. Вызов журналируется в llm_calls
(node=operator_senior). Очередь решения задаёт сценарий прогона
(scenario_of(operator_senior=[OperatorDecision(...)])).

Если сценарий не содержит очереди оператора, работает детерминированная
политика раздела 17 — «всегда подтверждать» (approve_all), «отклонять»
(reject_all) или «править сумму» (edit_first): так тесты механики остаются
мгновенными и детерминированными.
"""

import json
import time
from decimal import Decimal
from typing import Any, Literal

from langchain_core.messages import HumanMessage

from agents.config import ROLE_OPERATOR_SENIOR, load_config
from agents.engine import RunResult, SupportEngine
from agents.llm import STUB_SCENARIO_KEY, structured_runner
from agents.llm_stubs import StubScenario
from agents.runtime import LlmCallRecorder, log_llm_call, with_recorder
from agents.schemas import OperatorDecision
from db.store import Store

STUB_OPERATOR_ID = "eval_stub"
LLM_OPERATOR_ID = "op_llm_senior"

OperatorPolicy = Literal["approve_all", "reject_all", "edit_first"]


def _request_of(store: Store, request_id: str) -> dict[str, Any]:
    """Заявка из таблицы: ticket_id, суммы и основания для промпта оператора."""
    row = store.conn.execute(
        "SELECT ticket_id, amounts_total, grounds FROM approval_requests WHERE request_id = ?",
        (request_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"Заявка {request_id} не найдена в approval_requests")
    return dict(row)


def _operator_prompt(request: dict[str, Any], payload: dict[str, Any]) -> str:
    """Заявка на вход оператору: операции, суммы, основания из отчётов."""
    lines = ["Заявка на подтверждение сверхлимитных операций (решение старшего оператора):"]
    for op in payload.get("operations") or []:
        lines.append(f"— {op['kind']} по {op['target_id']}: {float(op['amount']):.2f} ₽")
    lines.append(f"Итого по заявке: {float(request['amounts_total']):.2f} ₽")
    grounds = request.get("grounds")
    if grounds:
        lines.append("")
        lines.append("Основания (из отчётов специалистов):")
        for item in json.loads(grounds):
            points = "; ".join(item.get("client_points") or []) or "нет"
            lines.append(f"— пункт {item.get('plan_item_id')} ({item.get('intent')}): {points}")
    lines.append("")
    lines.append(
        "Верните решение: APPROVE — исполнить как есть, REJECT — отклонить,"
        " EDIT — исполнить с уменьшенными суммами (edited_operations)."
        " В comment коротко объясните решение."
    )
    return "\n".join(lines)


def _llm_operator_decision(
    store: Store,
    payload: dict[str, Any],
    scenario: StubScenario | None,
    claim_minutes: int,
) -> str | None:
    """Решение LLM-оператора по заявке из interrupt.

    Возвращает APPROVE/EDIT/REJECT или None, если сценарий не содержит
    очереди оператора либо выход не распознан — тогда решение принимает
    детерминированная политика (раздел 17).
    """
    if scenario is None or not scenario.role_script(ROLE_OPERATOR_SENIOR).structured:
        return None
    request = _request_of(store, payload["request_id"])
    cfg = load_config()
    config = {"configurable": {STUB_SCENARIO_KEY: scenario}}
    started = time.monotonic()
    recorder = LlmCallRecorder()
    decision_model: OperatorDecision | None = None
    error: str | None = None
    try:
        runner = structured_runner(ROLE_OPERATOR_SENIOR, OperatorDecision, cfg, config)
        raw = runner.invoke(
            [HumanMessage(content=_operator_prompt(request, payload))],
            config=with_recorder(config, recorder),
        )
        candidate = raw.get("parsed")
        if isinstance(candidate, OperatorDecision):
            decision_model = candidate
        else:
            error = "решение оператора не распознано"
    except Exception as exc:  # noqa: BLE001 — сбой оператора не должен терять заявку
        error = str(exc)[:200]
    log_llm_call(
        str(request["ticket_id"]),
        node="operator_senior",
        role=ROLE_OPERATOR_SENIOR,
        cfg=cfg,
        valid=decision_model is not None,
        latency_ms=(time.monotonic() - started) * 1000,
        recorder=recorder,
        store=store,
        error=error,
    )
    if decision_model is None:
        return None

    claim_ok, claim_status = store.claim_request(payload["request_id"], LLM_OPERATOR_ID, claim_minutes)
    if not claim_ok:
        raise RuntimeError(f"LLM-оператор не смог взять заявку {payload['request_id']}: {claim_status}")
    edited = None
    if decision_model.decision == "EDIT":
        edited = [
            {"kind": edit.kind, "target_id": edit.target_id, "amount": float(edit.amount)}
            for edit in decision_model.edited_operations
        ]
    store.decide_request(
        payload["request_id"],
        decision=decision_model.decision,
        operator_id=LLM_OPERATOR_ID,
        edited_operations=edited,
        # Сверхлимитные возвраты подтверждает старший оператор (раздел 12)
        operator_role="senior_operator",
    )
    return decision_model.decision


def decide_interrupt(
    store: Store,
    interrupt_payload: dict,
    *,
    policy: OperatorPolicy = "approve_all",
    claim_minutes: int = 15,
    scenario: StubScenario | None = None,
) -> str:
    """Записывает решение оператора по заявке из interrupt.

    Решение принимает LLM-оператор, когда сценарий прогона задаёт очередь
    operator_senior; иначе — детерминированная политика (раздел 17).
    Возвращает итоговый статус решения (APPROVE/EDIT/REJECT). Заявка проходит
    полный цикл PENDING → CLAIMED → APPROVED/REJECTED как у живого оператора.
    """
    llm_decision = _llm_operator_decision(store, interrupt_payload, scenario, claim_minutes)
    if llm_decision is not None:
        return llm_decision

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
    """Доводит тикет до конца: каждый interrupt обслуживается оператором
    (LLM по очереди сценария или детерминированная политика), затем граф
    возобновляется (раздел 21, «заглушка оператора»)."""
    rounds = 0
    while result.status == "INTERRUPTED" and result.interrupts:
        rounds += 1
        if rounds > 5:
            raise RuntimeError("Слишком много раундов подтверждений для одного тикета")
        for payload in result.interrupts:
            decide_interrupt(engine.store, payload, policy=policy, scenario=scenario)
        result = await engine.resume(result.ticket_id, scenario=scenario)
    return result
