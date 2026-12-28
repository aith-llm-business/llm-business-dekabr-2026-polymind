"""Общие фикстуры тестов мультиагентной системы.

Мини-набор синтетических данных строится прямо в тестовой БД (полный
генератор — data/synth/generate.py, волна 4). Все тесты идут на заглушках
LLM (StubScenario) без реальных ключей; сервисы Qdrant/embedder не
требуются — память деградирует мягко.
"""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from db.store import Store  # noqa: E402

# Списание за подписку — три дня назад от дня прогона: правило «меньше 7 дней»
RECENT_CHARGE = (datetime.now(UTC) - timedelta(days=3)).replace(tzinfo=None).isoformat(timespec="seconds")


@pytest.fixture(autouse=True)
def _no_live_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """Тесты не пишут в поднятый Qdrant и не ждут embedder: память деградирует мягко."""
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("EMBEDDER_URL", "http://127.0.0.1:9")


def seed_fixture_db(db_path: Path) -> Store:
    """Тестовый набор данных: два клиента, заказы, доставки, платежи,
    подписка, потерянная посылка с подтверждением перевозчика."""
    store = Store(db_path)
    conn = store.conn
    conn.executemany(
        "INSERT INTO customers (customer_id, full_name, email, phone, registered_at) VALUES (?, ?, ?, ?, ?)",
        [
            ("cust-anna", "Анна Смирнова", "anna@example.com", "+7 900 000-00-01", "2025-01-15"),
            ("cust-boris", "Борис Петров", "boris@example.com", "+7 900 000-00-02", "2025-03-02"),
        ],
    )
    conn.executemany(
        "INSERT INTO orders (order_id, customer_id, status, created_at, delivered_at, delivery_method,"
        " delivery_cost, total_amount) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            # Заказ Анны: доставлен (для статуса и обычного возврата)
            (
                "ord-1001",
                "cust-anna",
                "delivered",
                "2026-12-01T10:00:00",
                "2026-12-03T18:00:00",
                "courier",
                249.0,
                5249.0,
            ),
            # Заказ Бориса: в пути, потеря подтверждена перевозчиком
            ("ord-2001", "cust-boris", "shipping", "2026-11-20T09:00:00", None, "pickup", 0.0, 7990.0),
            # Заказ Бориса: оплачен, не передан в доставку (для отмены)
            ("ord-2002", "cust-boris", "paid", "2026-12-24T11:00:00", None, "pickup", 0.0, 1500.0),
            # Заказ Бориса: передан в доставку (отмена запрещена)
            ("ord-2003", "cust-boris", "shipping", "2026-12-20T11:00:00", None, "courier", 249.0, 3200.0),
        ],
    )
    conn.executemany(
        "INSERT INTO order_items (item_id, order_id, title, quantity, price) VALUES (?, ?, ?, ?, ?)",
        [
            ("item-1001-1", "ord-1001", "Кофемолка BlitzMark MX-1200", 1, 2500.0),
            ("item-1001-2", "ord-1001", "Термокружка Arctix 350 мл", 2, 1250.0),
            ("item-2001-1", "ord-2001", "Наушники SoundPeak Q7", 1, 7990.0),
            ("item-2002-1", "ord-2002", "Коврик для мыши DeskLine M", 3, 500.0),
            ("item-2003-1", "ord-2003", "Клавиатура TypeWave TKL", 1, 3200.0),
        ],
    )
    conn.executemany(
        "INSERT INTO deliveries (delivery_id, order_id, carrier, status, deadline, delivered_at,"
        " carrier_confirmed_lost) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("del-1001", "ord-1001", "Курьер Сити", "delivered", "2026-12-04", "2026-12-03T18:00:00", 0),
            ("del-2001", "ord-2001", "ПунктВыдачи", "lost_confirmed", "2026-12-05", None, 1),
            ("del-2003", "ord-2003", "Курьер Сити", "in_transit", "2026-12-28", None, 0),
        ],
    )
    conn.executemany(
        "INSERT INTO payment_lines (line_id, customer_id, order_id, kind, amount, status, paid_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("pl-1001-goods", "cust-anna", "ord-1001", "goods", 5000.0, "paid", "2026-12-01T10:00:00"),
            ("pl-1001-delivery", "cust-anna", "ord-1001", "delivery", 249.0, "paid", "2026-12-01T10:00:00"),
            ("pl-2001-goods", "cust-boris", "ord-2001", "goods", 7990.0, "paid", "2026-11-20T09:00:00"),
            ("pl-2002-goods", "cust-boris", "ord-2002", "goods", 1500.0, "paid", "2026-12-24T11:00:00"),
            ("pl-2003-goods", "cust-boris", "ord-2003", "goods", 2951.0, "paid", "2026-12-20T11:00:00"),
            ("pl-2003-delivery", "cust-boris", "ord-2003", "delivery", 249.0, "paid", "2026-12-20T11:00:00"),
            ("pl-sub-boris", "cust-boris", None, "subscription", 299.0, "paid", RECENT_CHARGE),
        ],
    )
    conn.execute(
        "INSERT INTO subscriptions (subscription_id, customer_id, status, monthly_price,"
        " last_charge_at, last_line_id) VALUES (?, ?, ?, ?, ?, ?)",
        ("sub-boris", "cust-boris", "active", 299.0, RECENT_CHARGE, "pl-sub-boris"),
    )
    return store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    """Store с тестовыми данными на время теста."""
    s = seed_fixture_db(tmp_path / "synth.db")
    yield s
    s.close()


# Хелперы сценариев живут в src/agents/llm_stubs.py — их используют
# тесты, демо и eval; здесь они только реэкспортируются для краткости.
from agents.llm_stubs import scenario_of, struct_tool_call, tool_call  # noqa: E402, F401
