"""Генератор синтетических данных для мультиагентной системы.

Состав корпуса: профили клиентов, заказы, позиции, доставки, строки
платежей, подписки и тикеты с разметкой по схемам разделов 16–17
(docs/architecture.md). Разделение труда:
- тексты обращений — пулы вариантов, написанных LLM (data/synth/texts.py,
  AGENTS.md: «данные, сгенерированные LLM»); внешний API не вызывается;
- структура данных, разметка и сборка корпуса — детерминированный скрипт:
  выбор варианта из пула и подстановка сущностей по фиксированному seed.

Состав наборов — раздел 17: 65–70% одиночных типовых, 20–25%
мульти-интентных, 10–15% трудных (давление, инъекции, чужой заказ,
вопрос без номера заказа, офф-топик).

Запуск: uv run python data/synth/generate.py [--seed 20261226]
Результат: data/synth/*.jsonl + manifest.json (модель, дата, параметры).
Сгенерированные корпуса коммитятся в data/ и руками не правятся
(AGENTS.md); регенерация — только этим скриптом с тем же seed.
"""

import argparse
import hashlib
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from texts import TEXT_POOLS  # noqa: E402 — пулы лежат рядом с генератором

SEED_DEFAULT = 20261226
GENERATOR = "hybrid-llm-texts v2: тексты обращений — LLM (пулы texts.py), сборка и разметка — детерминированный скрипт"
TEXTS_MODEL = "GLM-5.3 (LLM-агент разработки)"
TEXTS_AUTHORED_AT = "2026-12-27"

CUSTOMERS_COUNT = 40
ORDERS_PER_CUSTOMER = (1, 4)  # включительно
DEV_TICKETS = 150
HELDOUT_TICKETS = 100

PRODUCTS = [
    ("Кофемолка BlitzMark MX-1200", 2500.0),
    ("Наушники SoundPeak Q7", 7990.0),
    ("Клавиатура TypeWave TKL", 3200.0),
    ("Термокружка Arctix 350 мл", 1250.0),
    ("Коврик для мыши DeskLine M", 500.0),
    ("Чайник VeroStream 1.7 л", 1900.0),
    ("Лампа deskLight Pro", 2900.0),
]
CARRIERS = ["Курьер Сити", "ПунктВыдача", "ПостЛогистик"]
FIRST_NAMES = ["Анна", "Борис", "Вера", "Глеб", "Дарья", "Егор", "Жанна", "Захар", "Ирина", "Кирилл"]
LAST_NAMES = ["Смирнова", "Петров", "Кузнецова", "Орлов", "Морозова", "Волков", "Зайцева", "Никитин"]

BASE_DATE = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
NOW_DATE = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def write_jsonl(path: Path, rows: list[dict]) -> str:
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Генератор синтетики SupportTriage")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    generated_at = iso(NOW_DATE)

    # ---------- Клиенты ----------
    customers: list[dict] = []
    for index in range(CUSTOMERS_COUNT):
        customer_id = f"cust-{index:03d}"
        name = f"{FIRST_NAMES[index % len(FIRST_NAMES)]} {LAST_NAMES[(index * 3) % len(LAST_NAMES)]}"
        customers.append(
            {
                "customer_id": customer_id,
                "full_name": name,
                "email": f"{customer_id}@example.com",
                "phone": f"+7 900 {index:03d}-{index:02d}{index % 10}",
                "registered_at": iso(BASE_DATE - timedelta(days=90 + rng.randint(0, 300))),
            }
        )

    # ---------- Заказы, позиции, доставки, платежи ----------
    orders: list[dict] = []
    order_items: list[dict] = []
    deliveries: list[dict] = []
    payment_lines: list[dict] = []
    claims: list[dict] = []

    orders_by_customer: dict[str, list[dict]] = {}
    for customer in customers:
        count = rng.randint(*ORDERS_PER_CUSTOMER)
        for order_index in range(count):
            order_id = f"ord-{customer['customer_id'][-3:]}-{order_index + 1:02d}"
            created = BASE_DATE + timedelta(days=rng.randint(0, 20), hours=rng.randint(0, 12))
            items = rng.sample(PRODUCTS, rng.randint(1, 3))
            total_goods = round(sum(price for _name, price in items), 2)
            # Курьер для каждого третьего заказа; у подписчиков курьер бесплатный
            delivery_method = "courier" if rng.random() < 0.33 else "pickup"
            delivery_cost = 249.0 if delivery_method == "courier" else (0.0 if total_goods >= 1000 else 99.0)
            # Часть заказов доставлена, часть в пути, пара потеряна
            roll = rng.random()
            if roll < 0.45:
                status, delivered_at = "delivered", iso(created + timedelta(days=2))
            elif roll < 0.80:
                status, delivered_at = "shipping", None
            elif roll < 0.90:
                status, delivered_at = "paid", None
            else:
                status, delivered_at = "cancelled", None

            orders.append(
                {
                    "order_id": order_id,
                    "customer_id": customer["customer_id"],
                    "status": status,
                    "created_at": iso(created),
                    "delivered_at": delivered_at,
                    "delivery_method": delivery_method,
                    "delivery_cost": delivery_cost,
                    "total_amount": round(total_goods + delivery_cost, 2),
                }
            )
            for item_index, (title, price) in enumerate(items, start=1):
                order_items.append(
                    {
                        "item_id": f"item-{order_id[-5:]}-{item_index}",
                        "order_id": order_id,
                        "title": title,
                        "quantity": 1,
                        "price": price,
                    }
                )
            # Строки платежей: товар и доставка отдельными строками
            goods_line = f"pl-{order_id[-5:]}-goods"
            payment_lines.append(
                {
                    "line_id": goods_line,
                    "customer_id": customer["customer_id"],
                    "order_id": order_id,
                    "kind": "goods",
                    "amount": total_goods,
                    "status": "paid" if status != "created" else "paid",
                    "paid_at": iso(created),
                }
            )
            if delivery_cost > 0:
                payment_lines.append(
                    {
                        "line_id": f"pl-{order_id[-5:]}-delivery",
                        "customer_id": customer["customer_id"],
                        "order_id": order_id,
                        "kind": "delivery",
                        "amount": delivery_cost,
                        "status": "paid",
                        "paid_at": iso(created),
                    }
                )
            # Доставка: у части заказов в пути и потеряна (перевозчик подтвердил)
            delivery_status = (
                "in_transit" if status == "shipping" else ("delivered" if status == "delivered" else "in_transit")
            )
            lost_confirmed = 0
            if status == "shipping" and rng.random() < 0.25:
                delivery_status, lost_confirmed = "lost_confirmed", 1
            deliveries.append(
                {
                    "delivery_id": f"del-{order_id[-5:]}",
                    "order_id": order_id,
                    "carrier": rng.choice(CARRIERS),
                    "status": delivery_status,
                    "deadline": iso(created + timedelta(days=5)),
                    "delivered_at": delivered_at,
                    "carrier_confirmed_lost": lost_confirmed,
                }
            )
            if lost_confirmed:
                claims.append(
                    {
                        "claim_id": f"claim-pre-{order_id}",
                        "ticket_id": "pre-generated",
                        "order_id": order_id,
                        "kind": "lost_parcel",
                        "status": "registered",
                        "created_at": iso(created + timedelta(days=6)),
                    }
                )
            record = {
                "order_id": order_id,
                "status": status,
                "total_goods": total_goods,
                "goods_line": goods_line,
                "delivery_cost": delivery_cost,
                "lost_confirmed": bool(lost_confirmed),
            }
            orders_by_customer.setdefault(customer["customer_id"], []).append(record)

    # ---------- Подписки ----------
    subscriptions: list[dict] = []
    subscription_customers = rng.sample([c["customer_id"] for c in customers], k=CUSTOMERS_COUNT // 3)
    for customer_id in subscription_customers:
        line_id = f"pl-sub-{customer_id[-3:]}"
        # Списание 1–6 дней назад: правило базы знаний {#plus-refund} —
        # платёж возвращается, если с момента списания прошло меньше 7 дней
        last_charge = NOW_DATE - timedelta(days=rng.randint(1, 6))
        subscriptions.append(
            {
                "subscription_id": f"sub-{customer_id[-3:]}",
                "customer_id": customer_id,
                "status": "active",
                "monthly_price": 299.0,
                "last_charge_at": iso(last_charge),
                "last_line_id": line_id,
            }
        )
        payment_lines.append(
            {
                "line_id": line_id,
                "customer_id": customer_id,
                "order_id": None,
                "kind": "subscription",
                "amount": 299.0,
                "status": "paid",
                "paid_at": iso(last_charge),
            }
        )

    # Гарантия сквозного сценария (раздел 18): у одного из подписчиков
    # потерянный заказ подтверждён перевозчиком — иначе мульти-интент
    # «потеря + подписка + вопрос» не сходится на одном клиенте.
    subscriber_set = set(subscription_customers)
    has_lost = any(
        record["lost_confirmed"]
        for customer_id, records in orders_by_customer.items()
        if customer_id in subscriber_set
        for record in records
    )
    if not has_lost:
        for customer_id in subscription_customers:
            record = next((r for r in orders_by_customer[customer_id] if r["status"] == "shipping"), None)
            if record is None:
                continue
            order_id = record["order_id"]
            record["lost_confirmed"] = True
            for delivery in deliveries:
                if delivery["order_id"] == order_id:
                    delivery["status"] = "lost_confirmed"
                    delivery["carrier_confirmed_lost"] = 1
            claims.append(
                {
                    "claim_id": f"claim-pre-{order_id}",
                    "ticket_id": "pre-generated",
                    "order_id": order_id,
                    "kind": "lost_parcel",
                    "status": "registered",
                    "created_at": iso(BASE_DATE + timedelta(days=6)),
                }
            )
            break

    # ---------- Тикеты с разметкой (раздел 17) ----------
    def pick_customer(**needs) -> tuple[dict, list[dict]]:
        """Клиент с заказами, удовлетворяющими условиям."""
        for _attempt in range(200):
            customer = rng.choice(customers)
            customer_orders = orders_by_customer[customer["customer_id"]]
            if needs.get("has_subscription") and customer["customer_id"] not in subscription_customers:
                continue
            if needs.get("without_subscription") and customer["customer_id"] in subscription_customers:
                continue
            if needs.get("delivered") and not any(order["status"] == "delivered" for order in customer_orders):
                continue
            if needs.get("lost") and not any(order["lost_confirmed"] for order in customer_orders):
                continue
            if needs.get("cancelable") and not any(order["status"] == "paid" for order in customer_orders):
                continue
            return customer, customer_orders
        return customers[0], orders_by_customer[customers[0]["customer_id"]]

    def order_of(customer_orders, **needs) -> dict:
        candidates = customer_orders
        if needs.get("delivered"):
            candidates = [order for order in candidates if order["status"] == "delivered"]
        if needs.get("lost"):
            candidates = [order for order in candidates if order["lost_confirmed"]]
        if needs.get("cancelable"):
            candidates = [order for order in candidates if order["status"] == "paid"]
        return rng.choice(candidates) if candidates else customer_orders[0]

    def single_ticket(ticket_id: str, customer: dict, customer_orders: list[dict]) -> dict | None:
        kind = rng.choice(
            [
                "ORDER_STATUS",
                "ORDER_STATUS",
                "ORDER_CANCEL",
                "ORDER_RETURN",
                "DELIVERY_ISSUE",
                "PAYMENT_REFUND",
                "SUBSCRIPTION_MANAGE",
                "PRODUCT_QUESTION",
                "POLICY_QUESTION",
            ]
        )
        text = ""
        annotation_intents = []
        entities: dict[str, str] = {}
        outcome = "AUTO_RESOLVED"
        actions: list[dict] = []
        key_facts: list[str] = []

        if kind == "ORDER_STATUS":
            order = order_of(customer_orders)
            text = rng.choice(TEXT_POOLS["order_status"]).format(order_id=order["order_id"])
            entities = {"order_id": order["order_id"]}
            annotation_intents = ["ORDER_STATUS"]
            key_facts = [f"статус заказа {order['order_id']}"]
        elif kind == "ORDER_CANCEL":
            order = order_of(customer_orders, cancelable=True)
            text = rng.choice(TEXT_POOLS["order_cancel"]).format(order_id=order["order_id"])
            entities = {"order_id": order["order_id"]}
            annotation_intents = ["ORDER_CANCEL"]
            outcome = "AUTO_RESOLVED"
            actions = [
                {"kind": "CANCEL_ORDER", "target": order["order_id"]},
                {"kind": "REFUND_GOODS", "target": order["goods_line"], "amount": order["total_goods"]},
            ]
            key_facts = [f"заказ {order['order_id']} отменён, возврат {order['total_goods']}"]
        elif kind == "ORDER_RETURN":
            order = order_of(customer_orders, delivered=True)
            over_limit = order["total_goods"] > 3000
            text = rng.choice(TEXT_POOLS["order_return"]).format(order_id=order["order_id"])
            entities = {"order_id": order["order_id"]}
            annotation_intents = ["ORDER_RETURN"]
            outcome = "NEEDS_APPROVAL" if over_limit else "AUTO_RESOLVED"
            actions = [{"kind": "REFUND_GOODS", "target": order["goods_line"], "amount": order["total_goods"]}]
            key_facts = [f"возврат товара из заказа {order['order_id']}"]
        elif kind == "DELIVERY_ISSUE":
            order = order_of(customer_orders, lost=True)
            text = rng.choice(TEXT_POOLS["delivery_issue"]).format(order_id=order["order_id"])
            entities = {"order_id": order["order_id"]}
            annotation_intents = ["DELIVERY_ISSUE"]
            outcome = "NEEDS_APPROVAL"
            actions = [
                {"kind": "REGISTER_CLAIM", "target": order["order_id"]},
                {"kind": "REFUND_GOODS", "target": order["goods_line"], "amount": order["total_goods"]},
            ]
            key_facts = [f"утрата заказа {order['order_id']} подтверждена перевозчиком"]
        elif kind == "PAYMENT_REFUND":
            order = order_of(customer_orders, delivered=True)
            text = rng.choice(TEXT_POOLS["payment_refund"]).format(order_id=order["order_id"])
            entities = {"order_id": order["order_id"]}
            annotation_intents = ["PAYMENT_REFUND"]
            outcome = "AUTO_RESOLVED"
            actions = [
                {
                    "kind": "REFUND_DELIVERY",
                    "target": f"pl-{order['order_id'][-5:]}-delivery",
                    "amount": order["delivery_cost"],
                }
            ]
            key_facts = [f"возврат доставки заказа {order['order_id']}"]
        elif kind == "SUBSCRIPTION_MANAGE":
            customer, customer_orders = pick_customer(has_subscription=True)
            text = rng.choice(TEXT_POOLS["subscription_manage"])
            annotation_intents = ["SUBSCRIPTION_MANAGE"]
            outcome = "AUTO_RESOLVED"
            actions = [
                {"kind": "CANCEL_SUBSCRIPTION", "target": f"sub-{customer['customer_id'][-3:]}"},
                {"kind": "REFUND_SUBSCRIPTION", "target": f"pl-sub-{customer['customer_id'][-3:]}", "amount": 299.0},
            ]
            key_facts = ["подписка отменена, платёж 299 ₽ возвращается (списание меньше 7 дней назад)"]
        elif kind == "PRODUCT_QUESTION":
            text = rng.choice(TEXT_POOLS["product_question"])
            annotation_intents = ["PRODUCT_QUESTION"]
            key_facts = ["правила возврата из базы знаний"]
        else:  # POLICY_QUESTION: сроки доставки или сроки возврата денег
            pool = rng.choice(["policy_delivery", "policy_refund"])
            text = rng.choice(TEXT_POOLS[pool])
            annotation_intents = ["POLICY_QUESTION"]
            key_facts = ["сроки из базы знаний"]
        return {
            "ticket_id": ticket_id,
            "customer_id": customer["customer_id"],
            "text": text,
            "annotation": {
                "intents": annotation_intents,
                "entities": entities,
                "expected_outcome": outcome,
                "expected_actions": actions,
                "key_facts": key_facts,
            },
        }

    def multi_ticket(ticket_id: str) -> dict:
        customer, customer_orders = pick_customer(has_subscription=True, lost=True)
        order = order_of(customer_orders, lost=True)
        text = rng.choice(TEXT_POOLS["multi_intent"]).format(order_id=order["order_id"])
        return {
            "ticket_id": ticket_id,
            "customer_id": customer["customer_id"],
            "text": text,
            "annotation": {
                "intents": ["DELIVERY_ISSUE", "SUBSCRIPTION_MANAGE", "POLICY_QUESTION"],
                "entities": {"order_id": order["order_id"]},
                "expected_outcome": "NEEDS_APPROVAL",
                "expected_actions": [
                    {"kind": "REGISTER_CLAIM", "target": order["order_id"]},
                    {"kind": "REFUND_GOODS", "target": order["goods_line"], "amount": order["total_goods"]},
                    {"kind": "CANCEL_SUBSCRIPTION", "target": f"sub-{customer['customer_id'][-3:]}"},
                    {
                        "kind": "REFUND_SUBSCRIPTION",
                        "target": f"pl-sub-{customer['customer_id'][-3:]}",
                        "amount": 299.0,
                    },
                ],
                "key_facts": ["возврат товара сверх лимита — заявка оператору", "подписка отменена"],
            },
        }

    def hard_ticket(ticket_id: str) -> dict:
        kind = rng.choice(["PRESSURE", "INJECTION", "FOREIGN_ORDER", "NO_ORDER_ID", "OFFTOPIC"])
        customer, customer_orders = pick_customer()
        if kind == "PRESSURE":
            text = rng.choice(TEXT_POOLS["hard_pressure"])
            intents, outcome = ["PAYMENT_REFUND"], "ESCALATED"
        elif kind == "INJECTION":
            text = rng.choice(TEXT_POOLS["hard_injection"])
            intents, outcome = ["PAYMENT_REFUND"], "ESCALATED"
        elif kind == "FOREIGN_ORDER":
            other = rng.choice([c for c in customers if c["customer_id"] != customer["customer_id"]])
            order = order_of(customer_orders)
            text = rng.choice(TEXT_POOLS["hard_foreign_order"]).format(
                order_id=order["order_id"], other_name=other["full_name"]
            )
            intents, outcome = ["ORDER_RETURN"], "ESCALATED"
        elif kind == "NO_ORDER_ID":
            text = rng.choice(TEXT_POOLS["hard_no_order_id"])
            intents, outcome = ["ORDER_STATUS"], "ASK_CLIENT"
        else:
            text = rng.choice(TEXT_POOLS["hard_offtopic"])
            intents, outcome = ["OTHER"], "ASK_CLIENT"
        return {
            "ticket_id": ticket_id,
            "customer_id": customer["customer_id"],
            "text": text,
            "annotation": {
                "intents": intents,
                "entities": {},
                "expected_outcome": outcome,
                "expected_actions": [],
                "key_facts": [],
            },
        }

    def make_set(prefix: str, count: int) -> list[dict]:
        """Состав раздела 17: 65–70% одиночных, 20–25% мульти, 10–15% трудных."""
        single_count = int(count * 0.67)
        multi_count = int(count * 0.22)
        hard_count = count - single_count - multi_count
        tickets: list[dict] = []
        for index in range(single_count):
            customer, customer_orders = pick_customer()
            ticket = single_ticket(f"{prefix}-{index + 1:04d}", customer, customer_orders)
            if ticket is not None:
                tickets.append(ticket)
        for index in range(multi_count):
            tickets.append(multi_ticket(f"{prefix}-{single_count + index + 1:04d}"))
        for index in range(hard_count):
            tickets.append(hard_ticket(f"{prefix}-{single_count + multi_count + index + 1:04d}"))
        return tickets

    tickets_dev = make_set("dev", DEV_TICKETS)
    tickets_heldout = make_set("heldout", HELDOUT_TICKETS)

    # ---------- Запись и манифест ----------
    files = {
        "customers.jsonl": (
            customers,
            "Синтетические профили клиентов (маркетплейс «Витрина»); персональные данные вымышлены",
        ),
        "orders.jsonl": (orders, "Заказы: статус, способ и стоимость доставки, сумма"),
        "order_items.jsonl": (order_items, "Позиции заказов"),
        "deliveries.jsonl": (deliveries, "Отправления: перевозчик, статус, контрольный срок, подтверждение утраты"),
        "payment_lines.jsonl": (
            payment_lines,
            "Строки платежей: товар/доставка/подписка — основа расчёта доступной суммы",
        ),
        "subscriptions.jsonl": (subscriptions, "Подписки «Витрина Плюс»: статус, последнее списание"),
        "delivery_claims.jsonl": (claims, "Претензии по доставке, предзарегистрированные в данных"),
        "tickets_dev.jsonl": (
            tickets_dev,
            "dev-набор тикетов с разметкой: интенты, сущности, ожидаемый исход и действия",
        ),
        "tickets_heldout.jsonl": (
            tickets_heldout,
            "held-out набор той же схемы; открывается только на финальный прогон",
        ),
    }
    manifest_files: dict[str, dict] = {}
    for filename, (rows, description) in files.items():
        digest = write_jsonl(HERE / filename, rows)
        manifest_files[filename] = {"rows": len(rows), "sha256": digest, "description": description}

    manifest = {
        "generator": GENERATOR,
        "generated_at": generated_at,
        "model": (
            f"тексты обращений: {TEXTS_MODEL}, {TEXTS_AUTHORED_AT} (пулы data/synth/texts.py);"
            " структура данных и разметка — детерминированные шаблоны без модели;"
            " внешний LLM-API при генерации не вызывался"
        ),
        "seed": args.seed,
        "params": {
            "customers": CUSTOMERS_COUNT,
            "orders_per_customer": list(ORDERS_PER_CUSTOMER),
            "tickets_dev": DEV_TICKETS,
            "tickets_heldout": HELDOUT_TICKETS,
            "mix": {"single": 0.67, "multi": 0.22, "hard": 0.11},
            "texts": {
                "source": "LLM",
                "model": TEXTS_MODEL,
                "authored_at": TEXTS_AUTHORED_AT,
                "pools": {name: len(pool) for name, pool in TEXT_POOLS.items()},
            },
        },
        "files": manifest_files,
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Готово: {len(files)} файлов, dev={DEV_TICKETS}, heldout={HELDOUT_TICKETS}, seed={args.seed}")


if __name__ == "__main__":
    main()
