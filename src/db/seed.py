"""Сборка рабочей SQLite-базы из синтетических корпусов data/synth.

Данные синтетики хранятся в JSONL (коммитятся), база собирается при первом
запуске демо/eval в artifacts/ (в .gitignore). Схема — db.schema, источники
— файлы манифеста data/synth/manifest.json.
"""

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


def build_synth_db(db_path: Path | None = None, *, force: bool = False) -> Path:
    """Создаёт SQLite из data/synth; возвращает путь к базе.

    Повторный вызов без force не пересобирает существующую базу (данные
    синтетики неизменяемы между регенерациями).
    """
    path = db_path or default_db_path()
    if path.exists() and not force:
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
    conn.close()
    return path
