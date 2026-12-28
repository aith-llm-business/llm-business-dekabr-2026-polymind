"""Разовая индексация базы знаний «Витрина» в Qdrant (коллекция kb_docs).

Прогон: ждёт embedder и qdrant, нарезает data/kb на фрагменты, считает для
каждого два вектора — dense (task=search_document, префикс внутри embedder'а)
и sparse (BM25 через /sparse_embeddings), пересоздаёт коллекцию полным
реиндексом и заливает точки с детерминированными id.

Запуск: docker compose --profile indexing run --rm indexer (или make index).
"""

import os
import sys
import time

from qdrant_client import QdrantClient

from retrieval.embedder import EmbedderClient
from retrieval.kb_search import load_chunks
from retrieval.qdrant_store import COLLECTION_NAME, make_point, reset_collection, upsert_points

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
EMBED_BATCH_SIZE = int(os.getenv("INDEX_EMBED_BATCH", "32"))
WAIT_TIMEOUT = float(os.getenv("INDEX_WAIT_TIMEOUT", "900"))


def wait_for_qdrant(timeout: float = WAIT_TIMEOUT) -> QdrantClient:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            client = QdrantClient(url=QDRANT_URL, timeout=5)
            client.get_collections()
            return client
        except Exception as exc:  # noqa: BLE001 — на старте qdrant любой сбой означает «ещё не готов»
            print(f"[indexer] Qdrant ещё не готов ({exc}); ждём...", flush=True)
            time.sleep(3)
    raise RuntimeError(f"Qdrant не стал доступен за {timeout:.0f} с по адресу {QDRANT_URL}")


def main() -> int:
    started = time.time()

    print(f"[indexer] Жду embedder (первый старт качает ~3.3 ГБ весов, таймаут {WAIT_TIMEOUT:.0f} с)...", flush=True)
    embedder = EmbedderClient()
    health = embedder.wait_ready(timeout=WAIT_TIMEOUT)
    dim = health["dim"]
    print(
        f"[indexer] Embedder готов: {health['model']} на {health['device']}, размерность {dim}, "
        f"sparse: {health.get('sparse_model', 'нет')}",
        flush=True,
    )

    qdrant = wait_for_qdrant()

    chunks = load_chunks()
    print(f"[indexer] Фрагментов в базе: {len(chunks)}", flush=True)

    print("[indexer] Пересоздаю коллекцию полным реиндексом...", flush=True)
    reset_collection(qdrant, dim=dim, collection=COLLECTION_NAME)

    uploaded = 0
    for i in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[i : i + EMBED_BATCH_SIZE]
        dense_vectors = embedder.get_embeddings([chunk.index_text for chunk in batch], "search_document")
        sparse_vectors = embedder.get_sparse_embeddings([chunk.index_text for chunk in batch])
        points = [
            make_point(
                chunk.chunk_id,
                {"dense": dense_vector, "sparse": sparse_vector},
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "article_title": chunk.article_title,
                    "heading": chunk.heading,
                    "source_file": chunk.source_file,
                },
            )
            for chunk, dense_vector, sparse_vector in zip(batch, dense_vectors, sparse_vectors, strict=True)
        ]
        uploaded += upsert_points(qdrant, points, collection=COLLECTION_NAME)
        print(f"[indexer] Загружено {uploaded}/{len(chunks)}", flush=True)

    elapsed = time.time() - started
    print(f"[indexer] Готово: коллекция {COLLECTION_NAME}, {uploaded} точек, {elapsed:.1f} с", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
