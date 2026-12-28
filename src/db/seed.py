"""Сборка рабочей SQLite-базы из синтетических корпусов data/synth.

Данные синтетики хранятся в JSONL (коммитятся), база собирается при первом
запуске демо/eval в artifacts/ (в .gitignore). Схема — db.schema, источники
— файлы манифеста data/synth/manifest.json.
"""

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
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


def _today() -> date:
    return datetime.now(UTC).date()


def _schema_fingerprint() -> str:
    """Отпечаток базы: схема, корпуса и день сборки (даты сдвигаются к нему)."""
    digest = hashlib.sha256(format_schema_sql().encode("utf-8"))
    for filename in SOURCES.values():
        digest.update((SYNTH_DIR / filename).read_bytes())
    digest.update(_today().isoformat().encode())
    return digest.hexdigest()


def _shift_dates(row: dict, delta: timedelta) -> dict:
    """Сдвигает даты строки: правила с давностью («меньше 7 дней со списания»)
    должны срабатывать одинаково в любой день запуска."""
    shifted = dict(row)
    for column, value in row.items():
        if value and (column.endswith("_at") or column == "deadline"):
            shifted[column] = (datetime.fromisoformat(value) + delta).isoformat()
    return shifted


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

    Даты корпусов сдвигаются на столько дней, сколько прошло с даты генерации
    (generated_at в манифесте). Повторный вызов без force не пересобирает базу,
    если совпадает отпечаток: схема, корпуса и день сборки.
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
    manifest = json.loads((SYNTH_DIR / "manifest.json").read_text(encoding="utf-8"))
    delta = _today() - datetime.fromisoformat(manifest["generated_at"]).date()
    for table, filename in SOURCES.items():
        lines = (SYNTH_DIR / filename).read_text(encoding="utf-8").splitlines()
        rows = [_shift_dates(json.loads(line), delta) for line in lines if line.strip()]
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
