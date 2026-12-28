"""Открытие соединений SQLite: WAL и busy_timeout для своих баз (раздел 12).

Один процесс обрабатывает поток целиком (раздел 12), поэтому достаточно
синхронных соединений с явными транзакциями BEGIN IMMEDIATE для пишущих
операций денежного контура.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from db.schema import format_schema_sql

# busy_timeout: сколько ждём блокировку другой записи, мс (раздел 12)
BUSY_TIMEOUT_MS = 5000


def open_db(db_path: str | Path, *, ensure_schema: bool = True) -> sqlite3.Connection:
    """Открывает соединение с SQLite в режиме autocommit.

    isolation_level=None — управление транзакциями явное (BEGIN IMMEDIATE в
    денежном контуре); WAL и busy_timeout включаются по разделу 12.
    check_same_thread=False: инструменты агентов исполняются в рабочем
    потоке ToolNode, а соединение создано в потоке event loop; запись
    сериализуется самим SQLite (WAL + busy_timeout), параллельные пишущие
    транзакции денежного контура оформлены BEGIN IMMEDIATE.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None, timeout=BUSY_TIMEOUT_MS / 1000, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA foreign_keys=ON")
    if ensure_schema:
        conn.executescript(format_schema_sql())
    return conn


@contextmanager
def immediate_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Пишущая транзакция BEGIN IMMEDIATE: проверка и исполнение — атомарно
    (раздел 8, «проверка и исполнение — одна пишущая транзакция»); параллельный
    тикет не пройдёт между проверкой и записью."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")
