"""Обёртка над Qdrant для коллекции kb_docs.

Гибридный поиск: у каждой точки два именованных вектора — dense (эмбеддинг
FRIDA, Cosine) и sparse (BM25 через fastembed в embedder-сервисе; веса IDF
досчитывает Qdrant, в конфиге коллекции Modifier.IDF). Здесь живут только
точные поиски двух каналов: RRF-слияние списков делает ядро
(kb_search.fuse_rrf), потому что константа k серверного Fusion.RRF не
настраивается, а нам нужно крутить её через env.
Имя коллекции kb_docs зафиксировано в архитектуре (инструмент
ProductExpertAgent ищет именно в ней).
"""

import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    ScoredPoint,
    SearchParams,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

DEFAULT_QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "kb_docs")
DEFAULT_URL = os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def get_client(url: str | None = None) -> QdrantClient:
    """Новый клиент на каждый вызов: CLI/eval живут короткими процессами,
    indexer создаёт один клиент на прогон."""
    return QdrantClient(url=url or DEFAULT_URL)


def reset_collection(client: QdrantClient, dim: int, collection: str = COLLECTION_NAME) -> None:
    """Пересоздаёт коллекцию с нуля: переиндексация всегда полная, чтобы в базе
    не оставались фрагменты, удалённые или переименованные в исходных статьях.
    Размерность передаёт indexer — берёт её из /health embedder'а, а не из
    константы (она не задокументирована в карточке FRIDA). Modifier.IDF
    включает досчёт IDF-весов sparse-канала на стороне Qdrant (требование
    модели Qdrant/bm25 из fastembed)."""
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection_name=collection,
        vectors_config={DENSE_VECTOR_NAME: VectorParams(size=dim, distance=Distance.COSINE)},
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(
                index=SparseIndexParams(on_disk=False),
                modifier=Modifier.IDF,
            )
        },
    )


def make_point(chunk_id: str, vectors: dict, payload: dict) -> PointStruct:
    """Детерминированный id точки из стабильного id фрагмента: повторная
    индексация того же корпуса даёт те же id. vectors: {"dense": [...],
    "sparse": SparseVector}."""
    return PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"kb_docs:{chunk_id}")),
        vector={DENSE_VECTOR_NAME: vectors["dense"], SPARSE_VECTOR_NAME: vectors["sparse"]},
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


def search_dense(
    dense_vector: list[float],
    limit: int,
    collection: str = COLLECTION_NAME,
    client: QdrantClient | None = None,
    url: str | None = None,
) -> list[ScoredPoint]:
    """Точный поиск по dense-каналу (без приближённого HNSW — детерминизм для
    eval). score — косинус, мера семантической близости: на её шкале живут
    порог отсечения «нет в базе» и бусты multi-query."""
    own_client = client or get_client(url)
    try:
        return own_client.query_points(
            collection_name=collection,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
            search_params=SearchParams(exact=True),
        ).points
    finally:
        if own_client is not client:
            own_client.close()


def search_sparse(
    sparse_vector: SparseVector,
    limit: int,
    collection: str = COLLECTION_NAME,
    client: QdrantClient | None = None,
    url: str | None = None,
) -> list[ScoredPoint]:
    """Точный поиск по sparse-каналу (BM25, IDF-веса на стороне Qdrant).
    Пустой вектор (запрос из одних стоп-слов) — валидный случай, совпадений
    нет: возвращаем пустой список, а не ошибку."""
    if not sparse_vector.indices:
        return []
    own_client = client or get_client(url)
    try:
        return own_client.query_points(
            collection_name=collection,
            query=sparse_vector,
            using=SPARSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
            search_params=SearchParams(exact=True),
        ).points
    finally:
        if own_client is not client:
            own_client.close()
