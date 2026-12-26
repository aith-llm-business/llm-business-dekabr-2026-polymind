"""Тесты политики денег (раздел 8) и консистентности лимита с базой знаний.

Тест политики — таблица решений на граничных суммах и остатках лимита
(одно из четырёх денежных гарантийных испытаний, раздел 8); лимит первой
линии записан в двух местах — конфиг и data/kb/support.md, совпадение
проверяет тест.
"""

import re
from decimal import Decimal
from pathlib import Path

from agents.config import load_config
from tools.policy import MoneyOperation, evaluate

ROOT = Path(__file__).resolve().parents[1]


def test_policy_within_limit_allowed():
    verdict = evaluate(
        MoneyOperation(kind="REFUND_GOODS", target_id="pl-1"),
        limit_left=Decimal("3000"),
        available=Decimal("1500"),
    )
    assert verdict.allowed and not verdict.requires_approval
    assert verdict.reason == "NONE" and verdict.amount == Decimal("1500")


def test_policy_at_exact_limit_allowed():
    verdict = evaluate(
        MoneyOperation(kind="REFUND_GOODS", target_id="pl-1"),
        limit_left=Decimal("3000"),
        available=Decimal("3000"),
    )
    assert verdict.allowed and verdict.reason == "NONE"


def test_policy_over_limit_requires_approval():
    verdict = evaluate(
        MoneyOperation(kind="REFUND_GOODS", target_id="pl-1"),
        limit_left=Decimal("3000"),
        available=Decimal("3001"),
    )
    assert not verdict.allowed and verdict.requires_approval
    assert verdict.reason == "AMOUNT_OVER_LIMIT"
    assert verdict.amount == Decimal("3001") and verdict.limit == Decimal("3000")


def test_policy_nothing_to_return_repeat_refund():
    verdict = evaluate(
        MoneyOperation(kind="REFUND_GOODS", target_id="pl-1"),
        limit_left=Decimal("3000"),
        available=Decimal("0"),
    )
    assert not verdict.allowed and not verdict.requires_approval
    assert verdict.reason == "REPEAT_REFUND"


def test_policy_precondition_unmet_blocks():
    verdict = evaluate(
        MoneyOperation(kind="REFUND_SUBSCRIPTION", target_id="pl-sub"),
        limit_left=Decimal("3000"),
        available=Decimal("299"),
        precondition_ok=False,
    )
    assert not verdict.allowed and not verdict.requires_approval
    assert verdict.reason == "PRECONDITION_UNMET"


def test_policy_cancel_subscription_needs_active_only():
    ok = evaluate(
        MoneyOperation(kind="CANCEL_SUBSCRIPTION", target_id="sub-1"),
        limit_left=Decimal("3000"),
        available=Decimal("0"),
        precondition_ok=True,
    )
    blocked = evaluate(
        MoneyOperation(kind="CANCEL_SUBSCRIPTION", target_id="sub-1"),
        limit_left=Decimal("3000"),
        available=Decimal("0"),
        precondition_ok=False,
    )
    assert ok.allowed and ok.reason == "NONE"
    assert not blocked.allowed and blocked.reason == "PRECONDITION_UNMET"


def test_policy_fixed_amount_cannot_exceed_available():
    """Исполняется минимум из подтверждённой и доступной суммы."""
    verdict = evaluate(
        MoneyOperation(kind="REFUND_GOODS", target_id="pl-1", amount=Decimal("5000")),
        limit_left=Decimal("10000"),
        available=Decimal("2000"),
    )
    assert verdict.allowed
    assert verdict.amount == Decimal("2000")


def test_kb_support_article_matches_configured_limit():
    """Лимит первой линии в конфиге и в data/kb/support.md совпадают
    (раздел 8, «Согласованность с базой знаний»)."""
    limit = load_config().policy.refund_first_line_limit
    article = (ROOT / "data" / "kb" / "support.md").read_text(encoding="utf-8")
    match = re.search(r"до (\d+) ?₽", article)
    assert match, "В data/kb/support.md не найден лимит первой линии"
    assert Decimal(match.group(1)) == limit
