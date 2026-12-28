"""Скрипт очистки долгосрочной памяти (раздел 11): у каждого клиента
остаётся не более N последних фактов в коллекции customer_facts.

Запуск: make memory-prune KEEP=20
или:    uv run python -m memory.prune --keep 20 [--customer cust-000]
Требует живых Qdrant (make up); факты пишутся куратором с created_at.
"""

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Очистка устаревших фактов долгосрочной памяти")
    parser.add_argument("--keep", type=int, default=20, help="сколько последних фактов оставлять на клиента")
    parser.add_argument("--customer", type=str, default=None, help="очистить только этого клиента (иначе всех)")
    args = parser.parse_args()

    from memory.qdrant_memory import FACTS_COLLECTION, MemoryClient
    from retrieval.qdrant_store import get_client

    memory = MemoryClient()
    client = get_client(url=memory.qdrant_url)
    try:
        if not client.collection_exists(FACTS_COLLECTION):
            print(f"Коллекция {FACTS_COLLECTION} не существует — чистить нечего (make up + прогоны куратора)")
            return 0
        if args.customer:
            customers = [args.customer]
        else:
            points, _ = client.scroll(collection_name=FACTS_COLLECTION, limit=1000, with_payload=True)
            customers = sorted({str((point.payload or {}).get("customer_id")) for point in points if point.payload})
        total = 0
        for customer_id in customers:
            removed = memory.prune_customer_facts(customer_id, keep=args.keep)
            total += removed
            print(f"{customer_id}: удалено {removed}")
        print(f"Итого удалено: {total} (лимит {args.keep} фактов на клиента)")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
