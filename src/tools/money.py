"""Денежный контур: исполнение операций (раздел 8).

apply_operations — единственный инструмент с денежным побочным эффектом;
вызывается ТОЛЬКО кодом узлов money_check и money_execute, не моделью
(«тест сборки»: у BillingAgent его нет). Исполнение — одна пишущая
транзакция SQLite: проверка доступной суммы и вставка атомарны, поэтому
параллельный тикет не пройдёт между ними (раздел 8, пункт 8).

Ключи повтора: «тикет:вид:объект» — у компенсации и возврата за одну
доставку ключи разные (виды разные), у двух тикетов на один платёж — тоже.
Повтор с тем же ключом ничего не меняет.
"""

from dataclasses import dataclass
from datetime import UTC
from decimal import Decimal
from typing import Any

from db.connection import immediate_transaction
from db.store import Store
from tools.policy import MONEY_KINDS, MoneyOperation, evaluate

# Вид операции → вид строки платежа, к которой он применим
_LINE_KINDS = {
    "REFUND_GOODS": "goods",
    "REFUND_DELIVERY": "delivery",
    "COMPENSATE_DELIVERY": "delivery",
    "REFUND_SUBSCRIPTION": "subscription",
}

# Статусы подписки/заказа для предусловий операций
_PRECONDITION_DAYS = 7  # {#plus-refund}: возврат платежа за подписку


@dataclass
class ContourOp:
    """Операция на исполнение денежным контуром.

    amount — фиксированная сумма (правка оператора или подтверждённая
    заявка); None — полная доступная сумма по бухгалтерии.
    """

    kind: str
    target_id: str
    amount: Decimal | None = None
    approval_request_id: str | None = None


def ticket_limit_left(store: Store, ticket_id: str) -> Decimal:
    """Остаток лимита тикета: лимит из конфига минус исполненные операции
    тикета (раздел 8, пункт 1). Возвращает Decimal."""
    from agents.config import load_config

    limit = load_config().policy.refund_first_line_limit
    used = store.executed_limit_used(ticket_id)
    left = limit - used
    return left if left > Decimal("0") else Decimal("0")


def operation_precondition(store: Store, customer_id: str, operation: MoneyOperation) -> bool:
    """Предусловия операций по актуальному состоянию базы.

    - вид операции подходит к строке платежа, строка и подписка — этого
      клиента: target_id выбирает модель, доверять ему нельзя;
    - CANCEL_SUBSCRIPTION: подписка активна;
    - REFUND_SUBSCRIPTION: правило базы знаний {#plus-refund} — с момента
      последнего списания прошло меньше 7 дней;
    - COMPENSATE_DELIVERY: по заказу открыта претензия (розыск);
    - REFUND_DELIVERY: доставка верна к возврату (претензия/утрата или
      отменённый заказ);
    - REFUND_GOODS: товар подтверждён к возврату — потеря подтверждена
      перевозчиком ИЛИ заказ доставлен (обычный возврат товара).
    Целевая строка платежа должна существовать (для денежных операций).
    """
    from datetime import datetime

    line = store.get_payment_line(operation.target_id)
    if operation.kind == "CANCEL_SUBSCRIPTION":
        subscription = store.get_subscription(customer_id)
        return (
            subscription is not None
            and subscription["subscription_id"] == operation.target_id
            and subscription["status"] == "active"
        )

    if line is None or line["customer_id"] != customer_id or line["kind"] != _LINE_KINDS.get(operation.kind):
        return False

    if operation.kind == "REFUND_SUBSCRIPTION":
        subscription = store.get_subscription(customer_id)
        if subscription is None or not subscription.get("last_charge_at"):
            return False
        if subscription["last_line_id"] != operation.target_id:
            return False  # возвращается только последний платёж
        charged = datetime.fromisoformat(str(subscription["last_charge_at"]))
        if charged.tzinfo is not None:
            charged = charged.astimezone(UTC).replace(tzinfo=None)
        now = datetime.now(UTC).replace(tzinfo=None)
        age_days = (now - charged).days
        return 0 <= age_days < _PRECONDITION_DAYS

    # Операции по заказу: нужна целевая строка и предусловие по заказу.
    order_id = line.get("order_id")
    if order_id is None:
        return False
    order = store.get_order(order_id)
    if order is None or order["customer_id"] != customer_id:
        return False
    deliveries = store.get_deliveries(order_id)
    lost_confirmed = any(d["status"] == "lost_confirmed" for d in deliveries)
    claims = store.conn.execute("SELECT COUNT(*) AS n FROM delivery_claims WHERE order_id = ?", (order_id,)).fetchone()[
        "n"
    ]

    if operation.kind == "COMPENSATE_DELIVERY":
        # Компенсация доставки — сразу после открытия розыска ({#lost-compensation})
        return claims > 0 or lost_confirmed
    if operation.kind == "REFUND_DELIVERY":
        return claims > 0 or lost_confirmed or order["status"] == "cancelled"
    if operation.kind == "REFUND_GOODS":
        # Возврат стоимости товара до подтверждения утраты возможен только
        # по решению старшего оператора ({#lost-compensation}); без потери —
        # обычный возврат по доставленному заказу.
        return lost_confirmed or order["status"] in ("delivered", "cancelled")
    raise ValueError(f"Неизвестный вид операции: {operation.kind}")


def available_amount(store: Store, operation: MoneyOperation) -> Decimal:
    """Доступная сумма по строке платежа: оплачено минус возвраты и
    компенсации из любых тикетов. Для CANCEL_SUBSCRIPTION — 0 (не деньги)."""
    if operation.kind == "CANCEL_SUBSCRIPTION":
        return Decimal("0")
    line = store.get_payment_line(operation.target_id)
    if line is None:
        return Decimal("0")
    return Decimal(str(line["amount"])) - store.refunded_sum(operation.target_id)


def apply_operations(
    store: Store,
    *,
    ticket_id: str,
    customer_id: str,
    wave: int | None,
    operations: list[ContourOp],
) -> list[dict[str, Any]]:
    """Исполняет операции одной транзакцией (раздел 8).

    - ключ уже DONE → повтор без эффекта (страховка на падение процесса);
    - ключ в AWAITING_APPROVAL → исполнение подтверждённого: повторная
      проверка по актуальной бухгалтерии, сумма = минимум из подтверждённой
      и доступной (правкой в заявке можно только уменьшить);
    - новая операция: политика по актуальным данным; REPEAT_REFUND даёт
      SKIPPED, остальной отказ — SKIPPED с причиной вердикта.

    Возвращает список результатов {kind, target_id, amount, status, reason}.
    """
    results: list[dict[str, Any]] = []
    with immediate_transaction(store.conn):
        for op in operations:
            if op.kind not in MONEY_KINDS:
                raise ValueError(f"Неизвестный вид операции: {op.kind}")
            retry_key = f"{ticket_id}:{op.kind}:{op.target_id}"
            existing = store.conn.execute("SELECT * FROM money_operations WHERE retry_key = ?", (retry_key,)).fetchone()

            money_operation = MoneyOperation(kind=op.kind, target_id=op.target_id, amount=op.amount)
            available = available_amount(store, money_operation)
            limit_left = ticket_limit_left(store, ticket_id)
            precondition_ok = operation_precondition(store, customer_id, money_operation)

            if existing is not None and existing["status"] == "DONE":
                results.append(
                    _result(op, Decimal(str(existing["amount"])), "DONE", existing["verdict_reason"], idempotent=True)
                )
                continue

            if existing is not None and existing["status"] == "REJECTED_BY_OPERATOR":
                # Отказ оператора автоматика не отменяет: нужна новая заявка
                results.append(_result(op, Decimal("0"), "SKIPPED", existing["verdict_reason"]))
                continue

            if existing is not None and existing["status"] == "AWAITING_APPROVAL":
                # Исполнение подтверждённого оператором (раздел 8, пункт 5)
                if available <= 0 or not precondition_ok:
                    store.update_money_operation_status(
                        existing["op_id"],
                        "SKIPPED",
                        "REPEAT_REFUND" if available <= 0 else "PRECONDITION_UNMET",
                    )
                    results.append(
                        _result(
                            op, Decimal("0"), "SKIPPED", "REPEAT_REFUND" if available <= 0 else "PRECONDITION_UNMET"
                        )
                    )
                    continue
                approved = Decimal(str(existing["amount"]))
                exec_amount = min(approved if op.amount is None else min(approved, op.amount), available)
                _execute(store, ticket_id, op, exec_amount, existing["verdict_reason"], existing["op_id"], available)
                results.append(_result(op, exec_amount, "DONE", existing["verdict_reason"]))
                continue

            verdict = evaluate(money_operation, limit_left, available, precondition_ok=precondition_ok)
            if verdict.allowed:
                _insert_done(
                    store, ticket_id, wave, op, verdict.amount or Decimal("0"), verdict.reason, op.approval_request_id
                )
                _apply_side_effects(store, op)
                results.append(_result(op, verdict.amount or Decimal("0"), "DONE", verdict.reason))
            elif verdict.reason == "REPEAT_REFUND":
                _insert_row(
                    store, ticket_id, wave, op, Decimal("0"), "REPEAT_REFUND", "SKIPPED", op.approval_request_id
                )
                results.append(_result(op, Decimal("0"), "SKIPPED", "REPEAT_REFUND"))
            else:
                # AMOUNT_OVER_LIMIT здесь не исполняется (нужно решение
                # оператора); PRECONDITION_UNMET — отказ политики.
                _insert_row(store, ticket_id, wave, op, Decimal("0"), verdict.reason, "SKIPPED", op.approval_request_id)
                results.append(_result(op, Decimal("0"), "SKIPPED", verdict.reason))
    return results


def _execute(
    store: Store,
    ticket_id: str,
    op: ContourOp,
    amount: Decimal,
    verdict_reason: str,
    op_id: int,
    available: Decimal,
) -> None:
    """Исполнение подтверждённой операции: перевод AWAITING → DONE и эффекты."""
    from db.store import now_iso

    store.conn.execute(
        "UPDATE money_operations SET status = 'DONE', amount = ?, executed_at = ? WHERE op_id = ?",
        (float(amount), now_iso(), op_id),
    )
    _apply_side_effects(store, op)


def _insert_done(
    store: Store,
    ticket_id: str,
    wave: int | None,
    op: ContourOp,
    amount: Decimal,
    verdict_reason: str,
    approval_request_id: str | None,
) -> int:
    row = _insert_row(store, ticket_id, wave, op, amount, verdict_reason, "DONE", approval_request_id, executed=True)
    return int(row["op_id"])


def _insert_row(
    store: Store,
    ticket_id: str,
    wave: int | None,
    op: ContourOp,
    amount: Decimal,
    verdict_reason: str,
    status: str,
    approval_request_id: str | None,
    *,
    executed: bool = False,
) -> dict[str, Any]:
    from db.store import now_iso

    retry_key = f"{ticket_id}:{op.kind}:{op.target_id}"
    store.conn.execute(
        "INSERT INTO money_operations"
        " (ticket_id, wave, kind, target_id, retry_key, amount, verdict_reason, status,"
        "  approval_request_id, executed_at, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT(retry_key) DO UPDATE SET wave = excluded.wave, amount = excluded.amount,"
        " verdict_reason = excluded.verdict_reason, status = excluded.status,"
        " approval_request_id = excluded.approval_request_id, executed_at = excluded.executed_at"
        # Пропущенную операцию можно исполнить позже; остальные строки не трогаем
        " WHERE money_operations.status = 'SKIPPED'",
        (
            ticket_id,
            wave,
            op.kind,
            op.target_id,
            retry_key,
            float(amount),
            verdict_reason,
            status,
            approval_request_id,
            now_iso() if executed else None,
            now_iso(),
        ),
    )
    return dict(store.conn.execute("SELECT * FROM money_operations WHERE retry_key = ?", (retry_key,)).fetchone())


def _apply_side_effects(store: Store, op: ContourOp) -> None:
    """Эффекты исполнения: отмена подписки; строка платежа «возвращена»,
    когда возвраты покрыли её сумму."""
    if op.kind == "CANCEL_SUBSCRIPTION":
        store.conn.execute(
            "UPDATE subscriptions SET status = 'cancelled' WHERE subscription_id = ?",
            (op.target_id,),
        )
        return
    line = store.get_payment_line(op.target_id)
    if line is None:
        return
    refunded = store.refunded_sum(op.target_id)
    if refunded >= Decimal(str(line["amount"])):
        store.conn.execute(
            "UPDATE payment_lines SET status = 'refunded' WHERE line_id = ?",
            (op.target_id,),
        )


def _result(op: ContourOp, amount: Decimal, status: str, reason: str, *, idempotent: bool = False) -> dict[str, Any]:
    return {
        "kind": op.kind,
        "target_id": op.target_id,
        "amount": float(amount),
        "status": status,
        "reason": reason,
        "idempotent": idempotent,
    }
