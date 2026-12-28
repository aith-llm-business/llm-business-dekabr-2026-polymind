"""Денежный контур из трёх узлов кода (раздел 8): money_check, money_pause,
money_execute. Модели здесь нет: лимит на тикет и суммы считает код,
политика — чистая функция (tools/policy.py), исполнение — apply_operations
(tools/money.py), вызываемое только из этих узлов.

Почему узлов три: interrupt() после возобновления перезапускает узел с
начала; проверка, пауза и финальное исполнение разнесены, чтобы ничего не
выполнялось повторно. Заявка записывается до паузы и переживает перезапуск
процесса (таблица approval_requests).
"""

from decimal import Decimal

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from agents.plan import latest_reports
from agents.runtime import get_store, logger
from agents.schemas import ActionRecord, ClientPoint, PlanItem, SpecialistReport
from agents.state import TicketState
from tools.money import (
    ContourOp,
    apply_operations,
    available_amount,
    operation_precondition,
    ticket_limit_left,
)
from tools.policy import MONEY_KIND_LABELS, evaluate, format_rub

# Отчёт денежного контура: специалист в журнале (specialist_reports)
CONTOUR_NAME = "MONEY_CONTOUR"


# Начало факта о сверхлимитной операции: после решения оператора он устаревает
AWAITING_PREFIX = "Ждёт подтверждения старшего оператора"


def _money_items(plan: dict[str, PlanItem]) -> list[PlanItem]:
    return [item for item in plan.values() if item.money]


def _proposed_from_report(report: SpecialistReport | None) -> list[ActionRecord]:
    # Просит уточнение или человека — предложения ещё не окончательные
    if report is None or report.status not in ("RESOLVED", "PARTIAL"):
        return []
    return [action for action in report.actions if action.status == "PROPOSED"]


def _copy_with_actions(report: SpecialistReport, actions: list[ActionRecord], status: str) -> SpecialistReport:
    return report.model_copy(update={"actions": actions, "status": status})  # type: ignore[arg-type]


def _row_op_id(store, ticket_id: str, action: ActionRecord) -> int:
    """Находит строку money_operations по ключу повтора для обновления статуса."""
    retry_key = f"{ticket_id}:{action.kind}:{action.target_id}"
    row = store.conn.execute("SELECT op_id FROM money_operations WHERE retry_key = ?", (retry_key,)).fetchone()
    if row is None:
        raise ValueError(f"Нет строки money_operations для {retry_key}")
    return int(row["op_id"])


def collect_proposed_operations(state: TicketState) -> dict[str, list[ActionRecord]]:
    """Предложенные операции по пунктам денежной волны (актуальные отчёты)."""
    plan = state.get("plan") or {}
    actual = latest_reports(state.get("reports") or [])
    result: dict[str, list[ActionRecord]] = {}
    for item in _money_items(plan):
        proposed = _proposed_from_report(actual.get(item.id))
        if proposed:
            result[item.id] = proposed
    return result


def _evaluate_split(
    state: TicketState, operations: list[ActionRecord]
) -> tuple[list[ContourOp], list[tuple[ActionRecord, Decimal, Decimal, str]], list[tuple[ActionRecord, str]]]:
    """Первичная разбивка предложений: исполнить сразу / заявка оператору /
    отказ политики. Внутри apply_operations будет повторная проверка —
    здесь она нужна, чтобы отделить сверхлимитные (их не исполняем).

    Возвращает (immediate_ops, deferred[(action, amount, limit, reason)],
    skipped[(action, reason)]).
    """
    store = get_store()
    ticket_id = state["ticket_id"]
    customer_id = state["customer_id"]
    limit_left = ticket_limit_left(store, ticket_id)
    immediate: list[ContourOp] = []
    deferred: list[tuple[ActionRecord, Decimal, Decimal, str]] = []
    skipped: list[tuple[ActionRecord, str]] = []
    seen: set[tuple[str, str]] = set()
    planned: dict[str, Decimal] = {}  # строка платежа → уже занятая сумма
    for action in operations:
        if (action.kind, action.target_id) in seen:
            continue  # та же операция в другом пункте: результат общий
        seen.add((action.kind, action.target_id))
        op = ContourOp(kind=action.kind, target_id=action.target_id)
        available = available_amount(store, op) - planned.get(op.target_id, Decimal("0"))
        precondition_ok = operation_precondition(store, customer_id, op)
        verdict = evaluate(op, limit_left, available, precondition_ok=precondition_ok)
        if verdict.allowed or verdict.requires_approval:
            planned[op.target_id] = planned.get(op.target_id, Decimal("0")) + (verdict.amount or Decimal("0"))
        if verdict.allowed:
            immediate.append(op)
            if verdict.amount is not None:
                limit_left -= verdict.amount
        elif verdict.requires_approval:
            deferred.append((action, verdict.amount or Decimal("0"), verdict.limit or Decimal("0"), verdict.reason))
        else:
            skipped.append((action, verdict.reason))
    return immediate, deferred, skipped


async def money_check(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """Лимит на тикет: исполнить в пределах сразу, сверхлимитные оставить
    ждать подтверждения."""
    store = get_store()
    actual = latest_reports(state.get("reports") or [])
    by_item = collect_proposed_operations(state)
    if not by_item:
        return {}

    all_actions = [action for actions in by_item.values() for action in actions]
    immediate, deferred, skipped = _evaluate_split(state, all_actions)

    to_run = immediate + [ContourOp(kind=action.kind, target_id=action.target_id) for action, _reason in skipped]
    results: list[dict] = []
    if to_run:
        results = apply_operations(
            store,
            ticket_id=state["ticket_id"],
            customer_id=state["customer_id"],
            wave=state.get("wave_index"),
            operations=to_run,
        )
    results_by_key = {f"{state['ticket_id']}:{r['kind']}:{r['target_id']}": r for r in results}

    # Обновлённые отчёты по каждому затронутому пункту (раздел 8: статусы
    # операций контур записывает в отчёты, актуальный — последний по пункту).
    updated_reports: list[SpecialistReport] = []
    deferred_map = {(action.kind, action.target_id): (amount, limit) for action, amount, limit, _reason in deferred}
    for item_id, actions in by_item.items():
        new_actions: list[ActionRecord] = []
        points: list[ClientPoint] = []
        item_partial = False
        for action in actions:
            key = f"{state['ticket_id']}:{action.kind}:{action.target_id}"
            result = results_by_key.get(key)
            if result is not None:
                new_action = action.model_copy(
                    update={"status": result["status"], "amount": Decimal(str(result["amount"]))}
                )
                new_actions.append(new_action)
                if result["status"] == "DONE":
                    points.append(
                        ClientPoint(
                            text=(
                                "Подписка отменена"
                                if result["kind"] == "CANCEL_SUBSCRIPTION"
                                else f"Исполнено сразу: {MONEY_KIND_LABELS[result['kind']]},"
                                f" {format_rub(result['amount'])}"
                            ),
                            source="money_contour",
                        )
                    )
                elif result["status"] == "SKIPPED":
                    item_partial = True
                    points.append(
                        ClientPoint(
                            text=(
                                f"Не исполнено ({MONEY_KIND_LABELS[result['kind']]}):"
                                " возвращать уже нечего или условие не выполнено"
                            ),
                            source="money_contour",
                        )
                    )
                continue
            deferred_amount = deferred_map.get((action.kind, action.target_id))
            if deferred_amount is not None:
                amount, _limit = deferred_amount
                new_actions.append(action.model_copy(update={"status": "AWAITING_APPROVAL", "amount": amount}))
                points.append(
                    ClientPoint(
                        text=(f"{AWAITING_PREFIX}: {MONEY_KIND_LABELS[action.kind]}, {format_rub(amount)}"),
                        source="money_contour",
                    )
                )
            else:
                new_actions.append(action)
        report = actual.get(item_id)
        if report is None:
            report = SpecialistReport(
                plan_item_id=item_id,
                status="RESOLVED",
                failure_kind=None,
                clarification_question=None,
                suggested_intent=None,
                new_intent=None,
                actions=new_actions,
                client_points=points,
                policy_refs=[],
            )
        else:
            report = _copy_with_actions(report, new_actions, "PARTIAL" if item_partial else report.status)
            report = report.model_copy(update={"client_points": list(report.client_points) + points})
        updated_reports.append(report)

    return {"reports": updated_reports}


async def money_pause(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """Заявка в approval_requests до паузы; затем interrupt() (раздел 8).

    Запись идемпотентна по ключу «тикет:волна»: после возобновления узел
    выполняется с начала и повторную заявку не создаёт. Заявка переживает
    перезапуск процесса: живёт в таблице, не в снимке графа.
    """
    store = get_store()
    plan = state.get("plan") or {}
    actual = latest_reports(state.get("reports") or [])
    # После money_check сверхлимитные операции имеют статус AWAITING_APPROVAL
    # в актуальных отчётах пунктов денежной волны.
    awaiting_by_item: dict[str, list[ActionRecord]] = {}
    for item in _money_items(plan):
        report = actual.get(item.id)
        if report is None:
            continue
        awaiting = [action for action in report.actions if action.status == "AWAITING_APPROVAL"]
        if awaiting:
            awaiting_by_item[item.id] = awaiting
    if not awaiting_by_item:
        return {}

    ticket_id = state["ticket_id"]
    wave = state.get("wave_index", 0)

    # Одна операция может стоять в двух пунктах: в заявке она одна
    unique = {(a.kind, a.target_id): a for actions in awaiting_by_item.values() for a in actions}
    operations_payload = [
        {
            "kind": action.kind,
            "target_id": action.target_id,
            "amount": float(action.amount or Decimal("0")),
            "verdict_reason": "AMOUNT_OVER_LIMIT",
        }
        for action in unique.values()
    ]
    grounds = []
    for item_id, _actions in awaiting_by_item.items():
        report = actual.get(item_id)
        grounds.append(
            {
                "plan_item_id": item_id,
                "intent": plan[item_id].intent.intent if item_id in plan else None,
                "client_points": [point.text for point in (report.client_points if report else [])],
                "policy_refs": list(report.policy_refs) if report else [],
            }
        )

    request = store.create_approval_request(
        ticket_id=ticket_id,
        wave=wave,
        operations=operations_payload,
        grounds=grounds,
    )
    # Строки операций в money_operations со статусом AWAITING_APPROVAL:
    # money_execute переводит их в DONE/REJECTED по решению оператора.
    for payload_op in operations_payload:
        retry_key = f"{ticket_id}:{payload_op['kind']}:{payload_op['target_id']}"
        store.insert_money_operation(
            ticket_id=ticket_id,
            wave=wave,
            kind=payload_op["kind"],
            target_id=payload_op["target_id"],
            retry_key=retry_key,
            amount=Decimal(str(payload_op["amount"])),
            verdict_reason=payload_op["verdict_reason"],
            status="AWAITING_APPROVAL",
            approval_request_id=request["request_id"],
        )

    interrupt(
        {
            "request_id": request["request_id"],
            "ticket_id": ticket_id,
            "operations": operations_payload,
            "message": "Сверхлимитные операции ждут подтверждения старшего оператора",
        }
    )
    # Этот код выполняется только после решения оператора (узел перезапущен,
    # interrupt вернул значение вместо остановки графа).
    return {"pending_approval_id": request["request_id"]}


async def money_execute(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """Повторная проверка по актуальной бухгалтерии и исполнение
    подтверждённого оператором (раздел 8, пункт 5).

    Исполняется минимум из подтверждённой суммы и доступной: правкой в
    заявке можно только уменьшить возврат, завысить нельзя. Отклонённые
    операции не исполняются, пункт закрывается со статусом PARTIAL.
    """
    import json as _json

    store = get_store()
    request_id = state.get("pending_approval_id")
    request = store.get_approval_request(request_id) if request_id else None
    if request is None:
        request = store.latest_approval_request(state["ticket_id"])
    if request is None or request["status"] not in ("APPROVED", "REJECTED"):
        return {}

    decisions = store.get_decisions(request["request_id"])
    decision_row = decisions[-1] if decisions else None
    decision = decision_row["decision"] if decision_row else None
    # Гарантия раздела 8: сверхлимитная операция не исполняется без записи
    # решения человека в approval_decisions. Заявка в статусе APPROVED без
    # строки решения — нарушение инварианта: операции не исполняются.
    enforce_no_execution = request["status"] == "APPROVED" and decision is None
    if enforce_no_execution:
        logger.error(
            "Заявка %s в статусе APPROVED без записи решения оператора — исполнение заблокировано",
            request["request_id"],
        )
    requested: list[dict] = _json.loads(request["operations"])
    edited: dict[str, Decimal] | None = None
    if decision == "EDIT" and decision_row is not None and decision_row["edited_operations"]:
        edited = {
            f"{op['kind']}:{op['target_id']}": Decimal(str(op["amount"]))
            for op in _json.loads(decision_row["edited_operations"])
        }

    results: list[dict] = []
    if request["status"] == "APPROVED" and not enforce_no_execution:
        ops = []
        for op in requested:
            amount = None
            if edited is not None:
                amount = edited.get(f"{op['kind']}:{op['target_id']}")
            ops.append(
                ContourOp(
                    kind=op["kind"],
                    target_id=op["target_id"],
                    amount=amount,
                    approval_request_id=request["request_id"],
                )
            )
        results = apply_operations(
            store,
            ticket_id=state["ticket_id"],
            customer_id=state["customer_id"],
            wave=request["wave"],
            operations=ops,
        )
    results_by_key = {f"{r['kind']}:{r['target_id']}": r for r in results}

    plan = dict(state.get("plan") or {})
    actual = latest_reports(state.get("reports") or [])
    updated_reports: list[SpecialistReport] = []
    rejected_items: set[str] = set()
    for item_id, item in plan.items():
        if not item.money:
            continue
        report = actual.get(item_id)
        awaiting = [a for a in (report.actions if report else []) if a.status == "AWAITING_APPROVAL"]
        if report is None or not awaiting:
            continue
        new_actions: list[ActionRecord] = []
        points: list[ClientPoint] = []
        item_unresolved = False  # отклонено или нечего возвращать — пункт PARTIAL
        for action in report.actions:
            if action.status != "AWAITING_APPROVAL":
                new_actions.append(action)
                continue
            key = f"{action.kind}:{action.target_id}"
            result = results_by_key.get(key)
            if enforce_no_execution:
                new_actions.append(action.model_copy(update={"status": "SKIPPED"}))
                item_unresolved = True
                store.update_money_operation_status(
                    _row_op_id(store, state["ticket_id"], action),
                    "SKIPPED",
                    "NO_OPERATOR_DECISION",
                )
                points.append(
                    ClientPoint(
                        text=f"Не исполнено ({MONEY_KIND_LABELS[action.kind]}): нет записанного решения оператора",
                        source="money_contour",
                    )
                )
                continue
            if request["status"] == "REJECTED" or result is None:
                new_actions.append(action.model_copy(update={"status": "REJECTED_BY_OPERATOR"}))
                item_unresolved = True
                # Строка операции в money_operations — аудит (раздел 16)
                store.update_money_operation_status(
                    _row_op_id(store, state["ticket_id"], action),
                    "REJECTED_BY_OPERATOR",
                    "AMOUNT_OVER_LIMIT",
                )
                points.append(
                    ClientPoint(
                        text=f"Не исполнено ({MONEY_KIND_LABELS[action.kind]}): отклонено старшим оператором",
                        source="money_contour",
                    )
                )
            else:
                new_actions.append(
                    action.model_copy(update={"status": result["status"], "amount": Decimal(str(result["amount"]))})
                )
                if result["status"] == "DONE":
                    points.append(
                        ClientPoint(
                            text=(
                                "Исполнено после подтверждения оператора:"
                                f" {MONEY_KIND_LABELS[result['kind']]}, {format_rub(result['amount'])}"
                            ),
                            source="money_contour",
                        )
                    )
                elif result["status"] == "SKIPPED":
                    item_unresolved = True
                    store.update_money_operation_status(
                        _row_op_id(store, state["ticket_id"], action),
                        "SKIPPED",
                        "REPEAT_REFUND",
                    )
                    points.append(
                        ClientPoint(
                            text=(
                                f"Не исполнено ({MONEY_KIND_LABELS[action.kind]}):"
                                " возвращать уже нечего или условие не выполнено"
                            ),
                            source="money_contour",
                        )
                    )
        new_report = _copy_with_actions(report, new_actions, "PARTIAL" if item_unresolved else report.status)
        facts = [point for point in report.client_points if not point.text.startswith(AWAITING_PREFIX)]
        new_report = new_report.model_copy(update={"client_points": facts + points})
        updated_reports.append(new_report)
        if item_unresolved:
            rejected_items.add(item_id)
            item = plan[item_id].model_copy(update={"status": "PARTIAL"})
            plan[item_id] = item

    updates: dict = {"reports": updated_reports}
    if rejected_items:
        updates["plan"] = plan
    return updates
