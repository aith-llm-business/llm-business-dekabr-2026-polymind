"""Обёртка над Qdrant для коллекции kb_docs.

Коллекция с одним безымянным dense-вектором и расстоянием Cosine.
Имя коллекции kb_docs зафиксировано в архитектуре (инструмент
ProductExpertAgent ищет именно в ней).
"""

import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, ScoredPoint, SearchParams, VectorParams

DEFAULT_QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "kb_docs")
DEFAULT_URL = os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL)


def get_client(url: str | None = None) -> QdrantClient:
    """Новый клиент на каждый вызов: CLI/eval живут короткими процессами,
    indexer создаёт один клиент на прогон."""
    return QdrantClient(url=url or DEFAULT_URL)


def reset_collection(client: QdrantClient, dim: int, collection: str = COLLECTION_NAME) -> None:
    """Пересоздаёт коллекцию с нуля: переиндексация всегда полная, чтобы в базе
    не оставались фрагменты, удалённые или переименованные в исходных статьях.
    Размерность передаёт indexer — берёт её из /health embedder'а, а не из
    константы (она не задокументирована в карточке FRIDA)."""
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )


def make_point(chunk_id: str, vector: list[float], payload: dict) -> PointStruct:
    """Детерминированный id точки из стабильного id фрагмента: повторная
    индексация того же корпуса даёт те же id."""
    return PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"kb_docs:{chunk_id}")),
        vector=vector,
        payload=payload,
    )


def upsert_points(
    client: QdrantClient, points: list[PointStruct], batch_size: int = 64, collection: str = COLLECTION_NAME
) -> int:
    """Пакетная загрузка точек; возвращает число загруженных."""
    uploaded = 0
    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        client.upsert(collection_name=collection, points=batch, wait=True)
        uploaded += len(batch)
    return uploaded


def search_vectors(
    vector: list[float],
    limit: int,
    collection: str = COLLECTION_NAME,
    client: QdrantClient | None = None,
    url: str | None = None,
) -> list[ScoredPoint]:
    """Точный поиск (exact=True): без приближённого HNSW выдача воспроизводима
    на прогон eval — на коллекции в 50 фрагментов цена вопроса небольшая."""
    own_client = client or get_client(url)
    try:
        result = own_client.query_points(
            collection_name=collection,
            query=vector,
            limit=limit,
            with_payload=True,
            search_params=SearchParams(exact=True),
        )
        return result.points
    finally:
        if own_client is not client:
            own_client.close()
