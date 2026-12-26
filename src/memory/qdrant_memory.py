"""Долгосрочная память на Qdrant: факты о клиентах и сводки обращений.

Коллекции (раздел 11): customer_facts — факты MemoryCurator, читает intake;
resolved_tickets — сводки обращений с исходом, пишет MemoryCurator, читает
intake. Поиск всегда с фильтром по customer_id: факты одного клиента не
попадают в контекст другого.

Сервис может быть поднят не всегда (тесты идут без него): все операции
деградируют мягко — сбой возвращается пустым результатом и журнальной
заметкой, а не ошибкой тикета. Запись в память не влияет на исход тикета.
"""

import logging
import os
import uuid
from typing import Any

from agents.schemas import CuratedFact, MemoryFact

logger = logging.getLogger("agents.memory")

FACTS_COLLECTION = "customer_facts"
RESOLVED_COLLECTION = "resolved_tickets"
MEMORY_NAMESPACE = uuid.UUID("b97e1c54-2b31-5f0e-9a47-2f5c8f1e6a10")


class MemoryClient:
    """Клиент долгосрочной памяти: мягкая деградация при недоступном сервисе."""

    def __init__(self, *, qdrant_url: str | None = None, embedder_url: str | None = None) -> None:
        self.qdrant_url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.embedder_url = embedder_url or os.getenv("EMBEDDER_URL", "http://localhost:8100")

    # ---------- Чтение (intake) ----------

    def load_customer_context(
        self, customer_id: str, query: str, *, top_k: int = 5
    ) -> tuple[list[MemoryFact], list[MemoryFact]]:
        """Топ-k фактов клиента и сводки его прошлых обращений по запросу.

        Второй список — похожие решённые обращения (коллекция resolved_tickets).
        Сбой сервиса → пустые списки (intake собирает контекст из SQLite).
        """
        try:
            facts = self._search(FACTS_COLLECTION, customer_id, query, top_k, kind="fact")
            resolved = self._search(RESOLVED_COLLECTION, customer_id, query, top_k, kind="summary")
            return facts, resolved
        except Exception as exc:  # noqa: BLE001 — мягкая деградация по замыслу
            logger.warning("Память недоступна, контекст без фактов: %s", exc)
            return [], []

    def _search(self, collection: str, customer_id: str, query: str, top_k: int, *, kind: str) -> list[MemoryFact]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        from retrieval.embedder import EmbedderClient
        from retrieval.qdrant_store import get_client

        embedder = EmbedderClient(base_url=self.embedder_url)
        vector = embedder.get_embeddings([query], "search_query")[0]
        client = get_client(url=self.qdrant_url)
        try:
            hits = client.query_points(
                collection_name=collection,
                query=vector,
                query_filter=Filter(must=[FieldCondition(key="customer_id", match=MatchValue(value=customer_id))]),
                limit=top_k,
                with_payload=True,
            ).points
        finally:
            client.close()
        results: list[MemoryFact] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                MemoryFact(
                    text=str(payload.get("text", "")),
                    category=str(payload.get("category", "OTHER")),
                    source_ticket_id=str(payload.get("source_ticket_id", "")),
                )
            )
        return results

    # ---------- Запись (MemoryCurator) ----------

    def save_facts(self, customer_id: str, ticket_id: str, facts: list[CuratedFact]) -> bool:
        """Пишет факты тикета в customer_facts; source_ticket_id обязателен."""
        if not facts:
            return True
        try:
            from qdrant_client.models import PointStruct

            from db.store import now_iso
            from retrieval.embedder import EmbedderClient
            from retrieval.qdrant_store import get_client

            texts = [fact.text for fact in facts]
            vectors = EmbedderClient(base_url=self.embedder_url).get_embeddings(texts, "search_document")
            created_at = now_iso()
            points = [
                PointStruct(
                    id=str(uuid.uuid5(MEMORY_NAMESPACE, f"{customer_id}:{ticket_id}:{index}")),
                    vector=vector,
                    payload={
                        "customer_id": customer_id,
                        "source_ticket_id": ticket_id,
                        "text": fact.text,
                        "category": fact.category,
                        "created_at": created_at,
                    },
                )
                for index, (fact, vector) in enumerate(zip(facts, vectors, strict=True))
            ]
            client = get_client(url=self.qdrant_url)
            try:
                self._ensure_collection(client, FACTS_COLLECTION, len(vectors[0]))
                client.upsert(collection_name=FACTS_COLLECTION, points=points)
            finally:
                client.close()
            return True
        except Exception as exc:  # noqa: BLE001 — запись в память не влияет на исход
            logger.warning("Не удалось записать факты в память: %s", exc)
            return False

    def save_ticket_summary(
        self,
        customer_id: str,
        ticket_id: str,
        *,
        summary: str,
        intents: list[str],
        outcome: str,
    ) -> bool:
        """Пишет сводку обращения в resolved_tickets (раздел 11)."""
        try:
            from qdrant_client.models import PointStruct

            from retrieval.embedder import EmbedderClient
            from retrieval.qdrant_store import get_client

            vector = EmbedderClient(base_url=self.embedder_url).get_embeddings([summary], "search_document")[0]
            point_id = str(uuid.uuid5(MEMORY_NAMESPACE, f"{customer_id}:summary:{ticket_id}"))
            client = get_client(url=self.qdrant_url)
            try:
                self._ensure_collection(client, RESOLVED_COLLECTION, len(vector))
                client.upsert(
                    collection_name=RESOLVED_COLLECTION,
                    points=[
                        PointStruct(
                            id=point_id,
                            vector=vector,
                            payload={
                                "customer_id": customer_id,
                                "source_ticket_id": ticket_id,
                                "text": summary,
                                "intents": intents,
                                "outcome": outcome,
                                "kind": "summary",
                            },
                        )
                    ],
                )
            finally:
                client.close()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Не удалось записать сводку в память: %s", exc)
            return False

    def prune_customer_facts(self, customer_id: str, *, keep: int = 20) -> int:
        """Оставляет не более keep последних фактов клиента (раздел 11:
        «не более N последних фактов, устаревшие удаляются скриптом»).
        Возвращает число удалённых точек; сбой возвращает 0 (мягкая деградация).
        """
        try:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            from retrieval.qdrant_store import get_client

            client = get_client(url=self.qdrant_url)
            try:
                if not client.collection_exists(FACTS_COLLECTION):
                    return 0
                hits = client.scroll(
                    collection_name=FACTS_COLLECTION,
                    scroll_filter=Filter(must=[FieldCondition(key="customer_id", match=MatchValue(value=customer_id))]),
                    limit=1000,
                    with_payload=True,
                )[0]
                ordered = sorted(
                    hits,
                    key=lambda point: str((point.payload or {}).get("created_at", "")),
                    reverse=True,
                )
                stale_ids = [str(point.id) for point in ordered[keep:]]
                if stale_ids:
                    client.delete(collection_name=FACTS_COLLECTION, points=stale_ids)
                return len(stale_ids)
            finally:
                client.close()
        except Exception as exc:  # noqa: BLE001 — очистка не влияет на тикеты
            logger.warning("Очистка фактов не удалась: %s", exc)
            return 0

    def _ensure_collection(self, client: Any, collection: str, dim: int) -> None:
        """Создаёт коллекцию, если её нет; размерность — по факту эмбеддинга."""
        from qdrant_client.models import Distance, VectorParams

        if client.collection_exists(collection):
            return
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
