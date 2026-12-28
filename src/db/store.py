"""Фасад над SQLite: доменные чтения, журнал раздела 16, очередь заявок.

Store — единственная точка доступа к базе для инструментов, узлов графа и
движка запуска. Пишущие операции денежного контура используют
immediate_transaction из db.connection (проверка и исполнение — одна
транзакция, раздел 8).
"""

import json
import sqlite3
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from db.connection import immediate_transaction, open_db

MONEY_STATUS_DONE = "DONE"
MONEY_STATUS_AWAITING = "AWAITING_APPROVAL"
MONEY_STATUS_REJECTED = "REJECTED_BY_OPERATOR"
MONEY_STATUS_SKIPPED = "SKIPPED"


def now_iso() -> str:
    """Текущее время в ISO-формате (UTC) для журнальных записей."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    """Хранилище: соединение + репозитории доменных данных и журнала."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.conn: sqlite3.Connection = open_db(db_path)

    def close(self) -> None:
        self.conn.close()

    # ---------- Доменные данные ----------

    def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
        return dict(row) if row else None

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        return dict(row) if row else None

    def get_order_items(self, order_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM order_items WHERE order_id = ? ORDER BY item_id", (order_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def get_deliveries(self, order_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM deliveries WHERE order_id = ? ORDER BY delivery_id", (order_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def get_payment_lines(self, customer_id: str, *, order_id: str | None = None) -> list[dict[str, Any]]:
        """Строки платежей клиента; с фильтром по владельцу (раздел 6)."""
        if order_id is not None:
            rows = self.conn.execute(
                "SELECT * FROM payment_lines WHERE customer_id = ? AND order_id = ? ORDER BY line_id",
                (customer_id, order_id),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM payment_lines WHERE customer_id = ? ORDER BY paid_at, line_id",
                (customer_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_payment_line(self, line_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM payment_lines WHERE line_id = ?", (line_id,)).fetchone()
        return dict(row) if row else None

    def get_subscription(self, customer_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM subscriptions WHERE customer_id = ?", (customer_id,)).fetchone()
        return dict(row) if row else None

    def register_delivery_claim(self, ticket_id: str, order_id: str, kind: str) -> dict[str, Any]:
        """Регистрация претензии по доставке; повтор с тем же ключом
        «тикет:претензия:заказ» ничего не меняет (раздел 6, ключи повтора)."""
        claim_id = f"claim:{ticket_id}:{order_id}"
        self.conn.execute(
            "INSERT OR IGNORE INTO delivery_claims (claim_id, ticket_id, order_id, kind, status, created_at)"
            " VALUES (?, ?, ?, ?, 'registered', ?)",
            (claim_id, ticket_id, order_id, kind, now_iso()),
        )
        row = self.conn.execute("SELECT * FROM delivery_claims WHERE claim_id = ?", (claim_id,)).fetchone()
        return dict(row)

    def register_cancellation(self, ticket_id: str, order_id: str) -> dict[str, Any]:
        """Регистрация отмены заказа; идемпотентна по ключу «тикет:отмена:заказ»."""
        cancellation_id = f"cancel:{ticket_id}:{order_id}"
        self.conn.execute(
            "INSERT OR IGNORE INTO order_cancellations (cancellation_id, ticket_id, order_id, created_at)"
            " VALUES (?, ?, ?, ?)",
            (cancellation_id, ticket_id, order_id, now_iso()),
        )
        row = self.conn.execute(
            "SELECT * FROM order_cancellations WHERE cancellation_id = ?", (cancellation_id,)
        ).fetchone()
        return dict(row)

    # ---------- Деньги: доступная сумма и учёт лимита ----------

    def refunded_sum(self, target_id: str) -> Decimal:
        """Сумма уже исполненных возвратов и компенсаций по строке платежа
        из ЛЮБЫХ тикетов — основа правила «одни деньги возвращаются один раз»
        (раздел 8, пункт 8)."""
        row = self.conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total FROM money_operations"
            " WHERE target_id = ? AND status = ? AND kind != 'CANCEL_SUBSCRIPTION'",
            (target_id, MONEY_STATUS_DONE),
        ).fetchone()
        return Decimal(str(row["total"]))

    def executed_limit_used(self, ticket_id: str) -> Decimal:
        """Сколько лимита тикета уже израсходовано исполненными операциями
        (раздел 8, пункт 1: лимит — на тикет)."""
        row = self.conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total FROM money_operations WHERE ticket_id = ? AND status = ?",
            (ticket_id, MONEY_STATUS_DONE),
        ).fetchone()
        return Decimal(str(row["total"]))

    def insert_money_operation(
        self,
        *,
        ticket_id: str,
        wave: int | None,
        kind: str,
        target_id: str,
        retry_key: str,
        amount: Decimal,
        verdict_reason: str,
        status: str,
        approval_request_id: str | None = None,
    ) -> dict[str, Any]:
        """Вставка операции с ключом повтора: повтор с тем же ключом ничего
        не меняет и возвращает существующую запись (раздел 8, пункт 7).
        Пропущенную или отклонённую операцию новая заявка возвращает в работу."""
        self.conn.execute(
            "INSERT INTO money_operations"
            " (ticket_id, wave, kind, target_id, retry_key, amount, verdict_reason,"
            "  status, approval_request_id, executed_at, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(retry_key) DO UPDATE SET wave = excluded.wave, amount = excluded.amount,"
            " verdict_reason = excluded.verdict_reason, status = excluded.status,"
            " approval_request_id = excluded.approval_request_id, executed_at = excluded.executed_at"
            " WHERE money_operations.status IN ('SKIPPED', 'REJECTED_BY_OPERATOR')",
            (
                ticket_id,
                wave,
                kind,
                target_id,
                retry_key,
                float(amount),
                verdict_reason,
                status,
                approval_request_id,
                now_iso() if status == MONEY_STATUS_DONE else None,
                now_iso(),
            ),
        )
        row = self.conn.execute("SELECT * FROM money_operations WHERE retry_key = ?", (retry_key,)).fetchone()
        return dict(row)

    def update_money_operation_status(self, op_id: int, status: str, verdict_reason: str) -> None:
        self.conn.execute(
            "UPDATE money_operations SET status = ?, verdict_reason = ? WHERE op_id = ?",
            (status, verdict_reason, op_id),
        )

    def get_money_operations(self, ticket_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM money_operations WHERE ticket_id = ? ORDER BY op_id", (ticket_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    # ---------- Журнал (раздел 16) ----------

    def log_router_call(
        self,
        *,
        ticket_id: str,
        model: str,
        route: str,
        output: dict[str, Any],
        valid: bool,
        latency_ms: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO router_calls (ticket_id, model, route, output, valid, latency_ms,"
            " input_tokens, output_tokens, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ticket_id,
                model,
                route,
                json.dumps(output, ensure_ascii=False, default=str),
                int(valid),
                latency_ms,
                input_tokens,
                output_tokens,
                now_iso(),
            ),
        )

    def log_specialist_report(
        self,
        *,
        ticket_id: str,
        specialist: str,
        report: dict[str, Any],
        latency_ms: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO specialist_reports (ticket_id, specialist, plan_item_id, status, output,"
            " latency_ms, input_tokens, output_tokens, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ticket_id,
                specialist,
                report.get("plan_item_id", ""),
                report.get("status", ""),
                json.dumps(report, ensure_ascii=False, default=str),
                latency_ms,
                input_tokens,
                output_tokens,
                now_iso(),
            ),
        )

    def record_outcome(
        self,
        *,
        ticket_id: str,
        outcome: str,
        intents: list[str],
        customer_id: str | None = None,
        model_calls: int | None = None,
        total_tokens: int | None = None,
        duration_ms: float | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO ticket_outcomes (ticket_id, customer_id, outcome, intents, model_calls,"
            " total_tokens, duration_ms, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ticket_id,
                customer_id,
                outcome,
                json.dumps(intents, ensure_ascii=False),
                model_calls,
                total_tokens,
                duration_ms,
                now_iso(),
            ),
        )

    def log_llm_call(
        self,
        *,
        ticket_id: str,
        node: str,
        role: str,
        model: str,
        valid: bool,
        latency_ms: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        error: str | None = None,
    ) -> None:
        """Строка в llm_calls — сквозной журнал вызовов LLM всех узлов (§16)."""
        self.conn.execute(
            "INSERT INTO llm_calls (ticket_id, node, role, model, valid, latency_ms,"
            " input_tokens, output_tokens, error, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ticket_id,
                node,
                role,
                model,
                int(valid),
                latency_ms,
                input_tokens,
                output_tokens,
                error,
                now_iso(),
            ),
        )

    def ticket_llm_stats(self, ticket_id: str) -> tuple[int, int]:
        """Число вызовов модели и сумма токенов тикета по журналу llm_calls
        (§16, §17).

        Журнал покрывает все узлы с LLM: router, специалистов, composer,
        escalation, curator и LLM-оператора; предметные журналы (router_calls,
        specialist_reports) остаются источниками деталей по своим событиям.
        """
        row = self.conn.execute(
            "SELECT COUNT(*) AS calls,"
            " COALESCE(SUM(COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0)), 0) AS tokens"
            " FROM llm_calls WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        return int(row["calls"]), int(row["tokens"])

    def get_outcomes(self, ticket_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM ticket_outcomes WHERE ticket_id = ? ORDER BY outcome_id", (ticket_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def get_llm_calls(self, ticket_id: str) -> list[dict[str, Any]]:
        """Журнал llm_calls тикета: единый учёт вызовов LLM всех узлов."""
        rows = self.conn.execute(
            "SELECT * FROM llm_calls WHERE ticket_id = ? ORDER BY call_id", (ticket_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    # ---------- Очередь сообщений тикета (ticket_inbox, раздел 12) ----------

    def inbox_put(self, ticket_id: str, text: str) -> None:
        self.conn.execute(
            "INSERT INTO ticket_inbox (ticket_id, text, received_at) VALUES (?, ?, ?)",
            (ticket_id, text, now_iso()),
        )

    def inbox_drain(self, ticket_id: str) -> list[str]:
        """Забирает накопившиеся сообщения тикета и помечает их обработанными."""
        rows = self.conn.execute(
            "SELECT message_id, text FROM ticket_inbox WHERE ticket_id = ? AND consumed = 0 ORDER BY message_id",
            (ticket_id,),
        ).fetchall()
        if not rows:
            return []
        self.conn.execute(
            f"UPDATE ticket_inbox SET consumed = 1 WHERE message_id IN ({','.join('?' * len(rows))})",
            [row["message_id"] for row in rows],
        )
        return [row["text"] for row in rows]

    # ---------- Очередь заявок (approval_requests, разделы 8 и 12) ----------

    def create_approval_request(
        self,
        *,
        ticket_id: str,
        wave: int,
        operations: list[dict[str, Any]],
        grounds: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Запись заявки до паузы; идемпотентна по ключу «тикет:волна»
        (раздел 8, пункт 3)."""
        dedup_key = f"{ticket_id}:{wave}"
        self.conn.execute(
            "INSERT OR IGNORE INTO approval_requests"
            " (request_id, ticket_id, wave, dedup_key, operations, amounts_total, grounds,"
            "  status, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)",
            (
                f"req:{dedup_key}",
                ticket_id,
                wave,
                dedup_key,
                json.dumps(operations, ensure_ascii=False, default=str),
                float(sum(Decimal(str(op["amount"])) for op in operations)),
                json.dumps(grounds, ensure_ascii=False, default=str),
                now_iso(),
            ),
        )
        return self.get_approval_request(f"req:{dedup_key}")  # type: ignore[return-value]

    def get_approval_request(self, request_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM approval_requests WHERE request_id = ?", (request_id,)).fetchone()
        return dict(row) if row else None

    def latest_approval_request(self, ticket_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM approval_requests WHERE ticket_id = ? ORDER BY created_at DESC, request_id DESC LIMIT 1",
            (ticket_id,),
        ).fetchone()
        return dict(row) if row else None

    def claim_request(self, request_id: str, operator_id: str, claim_minutes: int) -> tuple[bool, str]:
        """First-claim (раздел 12): PENDING → CLAIMED тем, кто взял первым;
        второй оператор получает «взята другим». Возвращает (успех, статус)."""
        from datetime import datetime

        with immediate_transaction(self.conn):
            row = self.conn.execute(
                "SELECT status, claimed_by, claim_expires_at FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return False, "NOT_FOUND"
            if row["status"] == "PENDING":
                self._set_claim(request_id, operator_id, claim_minutes)
                return True, "CLAIMED"
            # Истёкший claim возвращается к PENDING и может быть взят заново.
            if row["status"] == "CLAIMED" and row["claim_expires_at"] is not None:
                expired = datetime.fromisoformat(row["claim_expires_at"]) < datetime.now(UTC)
                if expired:
                    self.conn.execute(
                        "UPDATE approval_requests SET status = 'PENDING', claimed_by = NULL,"
                        " claim_expires_at = NULL WHERE request_id = ?",
                        (request_id,),
                    )
                    self._set_claim(request_id, operator_id, claim_minutes)
                    return True, "CLAIMED_EXPIRED"
                return False, "CLAIMED_BY_OTHER"
            return False, str(row["status"])

    def _set_claim(self, request_id: str, operator_id: str, claim_minutes: int) -> None:
        self.conn.execute(
            "UPDATE approval_requests SET status = 'CLAIMED', claimed_by = ?, claim_expires_at = ?"
            " WHERE request_id = ?",
            (operator_id, expires_iso(claim_minutes), request_id),
        )

    def decide_request(
        self,
        request_id: str,
        *,
        decision: str,
        operator_id: str,
        edited_operations: list[dict[str, Any]] | None = None,
        operator_role: str = "operator",
    ) -> None:
        """Решение оператора: запись в approval_decisions (аудит, раздел 12)
        и перевод заявки в APPROVED/REJECTED. Решает только владелец
        действующего claim и только один раз. Подтверждения
        сверхлимитных операций — роль «старший оператор» (senior_operator);
        проверка роли против оператора — с аутентификацией, вне MVP."""
        if any(Decimal(str(op["amount"])) <= 0 for op in edited_operations or []):
            raise ValueError("Сумма в правке оператора должна быть больше нуля")
        with immediate_transaction(self.conn):
            row = self.conn.execute(
                "SELECT status, claimed_by, claim_expires_at, operations FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Заявка {request_id} не найдена")
            if decision == "EDIT":
                requested = {(op["kind"], op["target_id"]) for op in json.loads(row["operations"])}
                edited = {(op["kind"], op["target_id"]) for op in edited_operations or []}
                if not edited or not edited <= requested:
                    raise ValueError(f"Правка заявки {request_id} пустая или не про её операции")
            if row["status"] != "CLAIMED" or row["claimed_by"] != operator_id:
                raise ValueError(f"Заявка {request_id} не взята оператором {operator_id} (статус {row['status']})")
            if datetime.fromisoformat(row["claim_expires_at"]) < datetime.now(UTC):
                raise ValueError(f"Срок claim по заявке {request_id} истёк")
            self.conn.execute(
                "INSERT INTO approval_decisions (request_id, decision, edited_operations, operator_id,"
                " operator_role, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    decision,
                    json.dumps(edited_operations, ensure_ascii=False, default=str)
                    if edited_operations is not None
                    else None,
                    operator_id,
                    operator_role,
                    now_iso(),
                ),
            )
            final_status = "APPROVED" if decision in ("APPROVE", "EDIT") else "REJECTED"
            self.conn.execute(
                "UPDATE approval_requests SET status = ?, decided_at = ? WHERE request_id = ?",
                (final_status, now_iso(), request_id),
            )

    def get_decisions(self, request_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM approval_decisions WHERE request_id = ? ORDER BY decision_id",
            (request_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    # ---------- Эскалации ----------

    def save_escalation(self, *, ticket_id: str, package: dict[str, Any], reason: str, urgency: str) -> None:
        """Запись пакета эскалации кодом узла, а не инструментом модели (раздел 10)."""
        self.conn.execute(
            "INSERT INTO escalations (ticket_id, package, reason, urgency, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                ticket_id,
                json.dumps(package, ensure_ascii=False, default=str),
                reason,
                urgency,
                now_iso(),
            ),
        )


def expires_iso(claim_minutes: int) -> str:
    """Срок истечения claim для передачи в UPDATE (вынесено для переиспользования)."""
    from datetime import datetime, timedelta

    return (datetime.now(UTC) + timedelta(minutes=claim_minutes)).isoformat(timespec="seconds")
