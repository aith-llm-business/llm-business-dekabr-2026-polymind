"""Политика денежных операций — одна чистая функция (раздел 8).

evaluate(operation, limit_left, available) → PolicyVerdict живёт рядом с
инструментами; остаток лимита тикета и доступную сумму по строке платежа
передаёт вызывающий код. Ею пользуются предпросмотр BillingAgent,
money_check и money_execute.

Правила:
- CANCEL_SUBSCRIPTION — не деньги (0 ₽): зависит только от статуса подписки;
- возвраты: если вернуть уже нечего (available <= 0) — REPEAT_REFUND;
  сумма берётся по бухгалтерии (аргумент amount операции — только правка
  оператора, не источник истины);
- сумма сверх остатка лимита тикета — AMOUNT_OVER_LIMIT: исполнится только
  после решения оператора;
- невыполненное условие (потеря не подтверждена, подписка не активна и т.п.)
  — PRECONDITION_UNMET: проверяет вызывающий код и передаёт флагом,
  сама функция остаётся чистой.
"""

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

# Виды денежных операций. Деньги двигают только REFUND_*/COMPENSATE_*;
# CANCEL_SUBSCRIPTION меняет статус подписки и денег не касается.
MONEY_KINDS = {
    "REFUND_GOODS",
    "REFUND_DELIVERY",
    "REFUND_SUBSCRIPTION",
    "CANCEL_SUBSCRIPTION",
    "COMPENSATE_DELIVERY",
}

# Названия операций для текстов клиенту: коды видов в ответ не попадают
MONEY_KIND_LABELS = {
    "REFUND_GOODS": "возврат за товар",
    "REFUND_DELIVERY": "возврат за доставку",
    "REFUND_SUBSCRIPTION": "возврат за подписку",
    "CANCEL_SUBSCRIPTION": "отмена подписки",
    "COMPENSATE_DELIVERY": "компенсация доставки",
}


def format_rub(amount: Decimal | float) -> str:
    """Сумма для текста клиенту: копейки показываем, только если они есть."""
    value = Decimal(str(amount))
    return f"{value:.0f} ₽" if value == value.to_integral_value() else f"{value:.2f} ₽"


class MoneyOperation(BaseModel):
    """Операция для оценки политикой и исполнения денежным контуром.

    target_id — строка платежа (line_id) для возвратов или subscription_id
    для отмены подписки. amount — заданная сумма (правка оператора); None
    означает «полная доступная сумма по бухгалтерии».
    """

    kind: str
    target_id: str
    amount: Decimal | None = None


class PolicyVerdict(BaseModel):
    """Вердикт политики (раздел 8).

    allowed — исполнится без человека; requires_approval — сверхлимитная,
    нужна заявка оператору. Оба флага False при отказе политики
    (REPEAT_REFUND, PRECONDITION_UNMET): операция не исполняется вовсе.
    """

    allowed: bool
    requires_approval: bool
    reason: Literal["NONE", "AMOUNT_OVER_LIMIT", "PRECONDITION_UNMET", "REPEAT_REFUND"]
    amount: Decimal | None = None
    limit: Decimal | None = None


def evaluate(
    operation: MoneyOperation,
    limit_left: Decimal,
    available: Decimal,
    *,
    precondition_ok: bool = True,
) -> PolicyVerdict:
    """Чистая функция политики: операция + остаток лимита тикета + доступная
    сумма по строке платежа → вердикт.

    precondition_ok вычисляет вызывающий код по актуальному состоянию базы
    (потеря подтверждена, подписка активна, заказ ещё не в доставке и т.д.).
    """
    if operation.kind == "CANCEL_SUBSCRIPTION":
        if not precondition_ok:
            return PolicyVerdict(
                allowed=False,
                requires_approval=False,
                reason="PRECONDITION_UNMET",
                amount=None,
                limit=limit_left,
            )
        return PolicyVerdict(
            allowed=True,
            requires_approval=False,
            reason="NONE",
            amount=None,
            limit=limit_left,
        )

    if operation.kind not in MONEY_KINDS:
        raise ValueError(f"Неизвестный вид денежной операции: {operation.kind}")

    if not precondition_ok:
        return PolicyVerdict(
            allowed=False,
            requires_approval=False,
            reason="PRECONDITION_UNMET",
            amount=None,
            limit=limit_left,
        )

    # Суммы считает код: аргумент amount операции — только правка оператора.
    requested = operation.amount if operation.amount is not None else available
    if available <= 0:
        return PolicyVerdict(
            allowed=False,
            requires_approval=False,
            reason="REPEAT_REFUND",
            amount=Decimal("0"),
            limit=limit_left,
        )

    amount = min(requested, available)
    if amount > limit_left:
        return PolicyVerdict(
            allowed=False,
            requires_approval=True,
            reason="AMOUNT_OVER_LIMIT",
            amount=amount,
            limit=limit_left,
        )

    return PolicyVerdict(
        allowed=True,
        requires_approval=False,
        reason="NONE",
        amount=amount,
        limit=limit_left,
    )


class PolicyLimits(BaseModel):
    """Лимиты политики из config/models.yaml."""

    refund_first_line_limit: Decimal = Field(default=Decimal("3000"))
    approval_claim_minutes: int = 15
