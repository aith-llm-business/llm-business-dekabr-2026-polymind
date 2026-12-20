"""Обёртка над Qdrant для коллекции kb_docs.

Гибридный поиск: у каждой точки два именованных вектора — dense (эмбеддинг
FRIDA, Cosine) и sparse (BM25 через fastembed в embedder-сервисе). Веса IDF
для sparse-канала досчитывает Qdrant по коллекции (Modifier.IDF). Слияние
ранжированных списков — RRF (reciprocal rank fusion) на стороне Qdrant.
Имя коллекции kb_docs зафиксировано в архитектуре (инструмент
ProductExpertAgent ищет именно в ней).
"""

import math
import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    Modifier,
    PointStruct,
    Prefetch,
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


def search_hybrid(
    dense_vector: list[float],
    sparse_vector: SparseVector,
    channel_limit: int,
    collection: str = COLLECTION_NAME,
    client: QdrantClient | None = None,
    url: str | None = None,
) -> list[ScoredPoint]:
    """Гибридный поиск: оба канала ищут точно (exact=True, без приближённого
    HNSW — детерминизм для eval), слияние — RRF на стороне Qdrant. score в
    ответе — ранговый балл RRF, он безразмерный: уверенность в релевантности
    считается отдельно по dense-векторам (fetch_dense_scores). Пустой sparse
    (запрос из одних стоп-слов) — валидный случай: ищем только по dense."""
    own_client = client or get_client(url)
    try:
        prefetches = [
            Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                limit=channel_limit,
                params=SearchParams(exact=True),
            )
        ]
        if sparse_vector.indices:
            prefetches.append(
                Prefetch(
                    query=sparse_vector,
                    using=SPARSE_VECTOR_NAME,
                    limit=channel_limit,
                    params=SearchParams(exact=True),
                )
            )
        result = own_client.query_points(
            collection_name=collection,
            prefetch=prefetches,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=channel_limit,
            with_payload=True,
        )
        return result.points
    finally:
        if own_client is not client:
            own_client.close()


def fetch_dense_scores(
    ids: list[str],
    dense_vector: list[float],
    collection: str = COLLECTION_NAME,
    client: QdrantClient | None = None,
    url: str | None = None,
) -> dict[str, float]:
    """Честный dense-косинус для кандидатов RRF-слияния.

    RRF-score — ранговый балл без физического смысла, а порог отсечения
    «нет в базе» (RETRIEVAL_MIN_SCORE) и бусты multi-query живут на шкале
    косинуса. Поэтому для каждого кандидата достаём сохранённый dense-вектор
    и считаем косинус с вектором запроса; кандидат без вектора получает 0.0."""
    if not ids:
        return {}
    own_client = client or get_client(url)
    try:
        records = own_client.retrieve(collection_name=collection, ids=ids, with_payload=True, with_vectors=True)
    finally:
        if own_client is not client:
            own_client.close()
    # Ключ результата — chunk_id из payload: assemble_chunks читает скоры по нему.
    scores: dict[str, float] = {}
    for record in records:
        vector = (record.vector or {}).get(DENSE_VECTOR_NAME)
        chunk_id = (record.payload or {}).get("chunk_id", str(record.id))
        scores[chunk_id] = cosine_similarity(dense_vector, vector) if vector else 0.0
    return scores


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Косинус без numpy: ~1500 размерностей на десятки кандидатов за прогон —
    цена копеечная, а тяжёлых зависимостей в ядре прибавлять не хочется."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)
