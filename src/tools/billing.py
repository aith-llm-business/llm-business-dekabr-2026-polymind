"""Инструменты BillingAgent (разделы 6 и 8): только чтение и предпросмотр.

Денежных инструментов у агента нет: операции готовит он (PROPOSED),
исполняет денежный контур (src/tools/money.py — вызывается только кодом
узлов money_check/money_execute, не моделью).
"""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from agents.runtime import get_store
from db.store import Store
from tools.money import operation_precondition, ticket_limit_left
from tools.orders import _context, _json
from tools.policy import MoneyOperation, evaluate


@tool
def get_payment_lines(runtime: ToolRuntime, order_id: str = "") -> str:
    """Строки платежей клиента (товар, доставка, подписка); опционально
    по одному заказу. С фильтром по владельцу."""
    ctx = _context(runtime)
    store: Store = get_store()
    lines = store.get_payment_lines(ctx.customer_id, order_id=order_id or None)
    return _json(lines)


@tool
def get_subscription(runtime: ToolRuntime) -> str:
    """Подписка «Витрина Плюс» клиента и её статус."""
    ctx = _context(runtime)
    store: Store = get_store()
    subscription = store.get_subscription(ctx.customer_id)
    if subscription is None:
        return _json({"error": "NOT_FOUND", "message": "Активной подписки у клиента нет"})
    return _json(subscription)


@tool
def preview_money_operation(kind: str, target_id: str, runtime: ToolRuntime) -> str:
    """Предпросмотр денежной операции по политике: вердикт (исполнится сразу /
    нужна заявка оператору / нечего возвращать / условие не выполнено),
    доступная сумма и остаток лимита тикета. Ничего не исполняет."""
    ctx = _context(runtime)
    store: Store = get_store()
    operation = MoneyOperation(kind=kind, target_id=target_id)
    line = store.get_payment_line(target_id)
    available = _available_for(store, operation)
    precondition_ok = operation_precondition(store, ctx.customer_id, operation)
    verdict = evaluate(
        operation,
        ticket_limit_left(store, ctx.ticket_id),
        available,
        precondition_ok=precondition_ok,
    )
    payload: dict[str, Any] = {
        "operation": {"kind": kind, "target_id": target_id},
        "available": float(available),
        "line_amount": float(line["amount"]) if line else None,
        "verdict": verdict.model_dump(mode="json"),
    }
    return _json(payload)


BILLING_TOOLS = [get_payment_lines, get_subscription, preview_money_operation]


def _available_for(store: Store, operation: MoneyOperation) -> Decimal:
    """Доступная сумма по строке платежа: оплачено минус все возвраты и
    компенсации по ней из любых тикетов (раздел 8, пункт 8)."""
    line = store.get_payment_line(operation.target_id)
    if line is None:
        return Decimal("0")
    if operation.kind == "CANCEL_SUBSCRIPTION":
        return Decimal("0")
    return Decimal(str(line["amount"])) - store.refunded_sum(operation.target_id)


def subscription_cancel_allowed(store: Store, customer_id: str) -> bool:
    """Отмена подписки допустима, пока подписка активна (повторно не отменяется)."""
    subscription = store.get_subscription(customer_id)
    return subscription is not None and subscription["status"] == "active"


def subscription_refund_within_window(store: Store, customer_id: str, *, days: int = 7) -> bool:
    """Правило базы знаний {#plus-refund}: возврат последнего платежа — если
    с момента списания прошло меньше 7 дней."""
    subscription = store.get_subscription(customer_id)
    if subscription is None or not subscription.get("last_charge_at"):
        return False
    charged = datetime.fromisoformat(subscription["last_charge_at"])
    now = datetime.now(UTC).replace(tzinfo=None)
    return 0 <= (now - charged).days < days
