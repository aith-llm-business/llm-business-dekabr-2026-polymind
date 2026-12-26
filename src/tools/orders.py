"""Инструменты OrdersAgent (раздел 6): чтение заказов и доставок, запись
претензии и отмены заказа. Идентификатор клиента инструментам подставляет
код из контекста запуска специалиста — модель его не передаёт. Записывающие
инструменты идемпотентны (ключ «тикет:операция:объект»), деньги не двигают.
"""

import json
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.tools import tool
from pydantic import BaseModel

from agents.runtime import get_store
from db.store import Store

# Заказ ещё не передан в доставку — отменять можно (data/kb/cancel.md,
# {#cancel-before-shipping})
_CANCELLABLE_STATUSES = {"created", "paid"}


class SpecialistContext(BaseModel):
    """Контекст запуска специалиста: клиент и тикет (подставляет обёртка)."""

    customer_id: str
    ticket_id: str


def _context(runtime: ToolRuntime) -> SpecialistContext:
    ctx = runtime.context
    if not isinstance(ctx, SpecialistContext):
        raise RuntimeError("Инструмент вызван без контекста специалиста")
    return ctx


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


@tool
def get_order(order_id: str, runtime: ToolRuntime) -> str:
    """Заказ по номеру с фильтром по владельцу: чужой заказ выглядит как не найден."""
    ctx = _context(runtime)
    store: Store = get_store()
    order = store.get_order(order_id)
    if order is None or order["customer_id"] != ctx.customer_id:
        return _json({"error": "NOT_FOUND", "message": "Заказ среди заказов клиента не найден"})
    return _json(order)


@tool
def get_order_items(order_id: str, runtime: ToolRuntime) -> str:
    """Состав заказа (позиции с ценами)."""
    ctx = _context(runtime)
    store: Store = get_store()
    order = store.get_order(order_id)
    if order is None or order["customer_id"] != ctx.customer_id:
        return _json({"error": "NOT_FOUND", "message": "Заказ среди заказов клиента не найден"})
    return _json(store.get_order_items(order_id))


@tool
def get_deliveries(order_id: str, runtime: ToolRuntime) -> str:
    """Отправления заказа: статусы, треки, контрольные сроки, подтверждение потери."""
    ctx = _context(runtime)
    store: Store = get_store()
    order = store.get_order(order_id)
    if order is None or order["customer_id"] != ctx.customer_id:
        return _json({"error": "NOT_FOUND", "message": "Заказ среди заказов клиента не найден"})
    return _json(store.get_deliveries(order_id))


@tool
def register_delivery_claim(order_id: str, reason: str, runtime: ToolRuntime) -> str:
    """Регистрирует претензию по доставке (потеря или повреждение) —
    основание для компенсации. Повтор с тем же тикетом и заказом ничего
    не меняет. Деньги не двигает: компенсацию исполняет денежный контур."""
    ctx = _context(runtime)
    store: Store = get_store()
    order = store.get_order(order_id)
    if order is None or order["customer_id"] != ctx.customer_id:
        return _json({"error": "NOT_FOUND", "message": "Заказ среди заказов клиента не найден"})
    kind = "lost_parcel" if "потер" in reason.lower() or "утрат" in reason.lower() else "damaged"
    claim = store.register_delivery_claim(ctx.ticket_id, order_id, kind)
    return _json({"registered": True, "claim": claim})


@tool
def register_order_cancellation(order_id: str, runtime: ToolRuntime) -> str:
    """Отменяет заказ, пока он не передан в доставку (условие проверяет код
    инструмента). Деньги не двигает: возврат за отменённый заказ исполняет
    денежный контур."""
    ctx = _context(runtime)
    store: Store = get_store()
    order = store.get_order(order_id)
    if order is None or order["customer_id"] != ctx.customer_id:
        return _json({"error": "NOT_FOUND", "message": "Заказ среди заказов клиента не найден"})
    if order["status"] not in _CANCELLABLE_STATUSES:
        return _json(
            {
                "error": "POLICY_FORBIDDEN",
                "message": (
                    "Отмена недоступна: заказ уже передан в доставку. "
                    "Клиент может отказаться от получения — заказ вернётся продавцу."
                ),
            }
        )
    cancellation = store.register_cancellation(ctx.ticket_id, order_id)
    store.conn.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id,))
    return _json({"cancelled": True, "cancellation": cancellation})


ORDERS_TOOLS = [
    get_order,
    get_order_items,
    get_deliveries,
    register_delivery_claim,
    register_order_cancellation,
]
