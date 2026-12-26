"""Сборка рабочей SQLite-базы из синтетических корпусов data/synth.

Данные синтетики хранятся в JSONL (коммитятся), база собирается при первом
запуске демо/eval в artifacts/ (в .gitignore). Схема — db.schema, источники
— файлы манифеста data/synth/manifest.json.
"""

import hashlib
import json
from pathlib import Path

from db.connection import open_db
from db.schema import format_schema_sql

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNTH_DIR = REPO_ROOT / "data" / "synth"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

# Таблица ← файл синтетики
SOURCES = {
    "customers": "customers.jsonl",
    "orders": "orders.jsonl",
    "order_items": "order_items.jsonl",
    "deliveries": "deliveries.jsonl",
    "payment_lines": "payment_lines.jsonl",
    "subscriptions": "subscriptions.jsonl",
    "delivery_claims": "delivery_claims.jsonl",
}


def default_db_path() -> Path:
    return ARTIFACTS_DIR / "synth.sqlite3"


def _schema_fingerprint() -> str:
    return hashlib.sha256(format_schema_sql().encode("utf-8")).hexdigest()


def _fingerprint_matches(path: Path) -> bool:
    """База актуальна, если её отпечаток схемы совпадает с текущим DDL."""
    if not path.exists():
        return False
    conn = open_db(path, ensure_schema=False)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT)")
        row = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_fingerprint'").fetchone()
        return row is not None and row["value"] == _schema_fingerprint()
    finally:
        conn.close()


def build_synth_db(db_path: Path | None = None, *, force: bool = False) -> Path:
    """Создаёт SQLite из data/synth; возвращает путь к базе.

    Повторный вызов без force не пересобирает существующую базу, если её
    отпечаток схемы совпадает (данные синтетики неизменяемы между
    регенерациями); при изменении DDL база перестраивается.
    """
    path = db_path or default_db_path()
    if not force and _fingerprint_matches(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    # Схема создаётся явно: open_db с ensure_schema=False — база пустая
    conn = open_db(path, ensure_schema=False)
    conn.executescript(format_schema_sql())
    for table, filename in SOURCES.items():
        source = SYNTH_DIR / filename
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        columns = list(rows[0].keys())
        placeholders = ",".join("?" for _ in columns)
        conn.executemany(
            f"INSERT INTO {table} ({','.join(columns)}) VALUES ({placeholders})",
            [tuple(row[column] for column in columns) for row in rows],
        )
    conn.execute("CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_fingerprint', ?)",
        (_schema_fingerprint(),),
    )
    conn.close()
    return path
