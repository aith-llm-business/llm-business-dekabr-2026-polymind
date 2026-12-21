"""Сервис эмбеддингов: единственное место, где живут FRIDA и BM25.

API совместим с churn_copilot: POST /embeddings {texts, task} -> {embeddings}.
Префиксы задач (search_query / search_document) навешиваются здесь —
клиенты ядра об этой детали модели не знают. /health после загрузки модели
отдаёт размерность dense-вектора: indexer берёт её оттуда при создании коллекции.

Гибридный поиск: кроме dense-векторов FRIDA сервис считает sparse-векторы BM25
(модель Qdrant/bm25 из fastembed: токенизация, русский стеммер и стоп-слова;
IDF досчитывает Qdrant по коллекции, поэтому в её конфиге Modifier.IDF).
POST /sparse_embeddings {texts} -> {sparse: [{indices, values}]}.
"""

import os
import warnings
from contextlib import asynccontextmanager
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastembed import SparseTextEmbedding
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore", category=FutureWarning)

DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "ai-forever/FRIDA")
SPARSE_MODEL_NAME = os.getenv("EMBEDDING_SPARSE_MODEL", "Qdrant/bm25")
SPARSE_LANGUAGE = os.getenv("EMBEDDING_SPARSE_LANGUAGE", "russian")
# Средняя длина документа корпуса в токенах после стоп-слов и стемминга —
# параметр нормировки длины BM25 (doc_len / avg_len в формуле скоринга).
# Замер корпуса data/kb токенизатором модели 2026-12-20: 36.5 (21–57);
# дефолт fastembed 256 рассчитан на другой масштаб и размывает нормировку.
# При смене корпуса — перемерить.
SPARSE_AVG_LEN = float(os.getenv("EMBEDDING_SPARSE_AVG_LEN", "37"))
CACHE_DIR = os.getenv("EMBEDDING_CACHE_DIR", "/app/cache")
# Порт зафиксирован: на 8100 завязаны EXPOSE/CMD образа, ports и healthcheck
# в docker-compose.yml — переменная окружения здесь не работает.
MAX_BATCH_SIZE = int(os.getenv("EMBEDDING_MAX_BATCH", "64"))

# Префиксы задач FRIDA: обучение модели подразумевает разные префиксы для
# документов при индексации и для запросов при поиске; без них качество
# поиска заметно падает (см. карточку модели).
TASK_PREFIXES: dict[str, str] = {
    "search_query": "search_query: ",
    "search_document": "search_document: ",
    "paraphrase": "paraphrase: ",
}

model: SentenceTransformer | None = None
sparse_model: SparseTextEmbedding | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, sparse_model
    print(f"[embedder] Загружаю {MODEL_NAME} на {DEVICE} (первый старт качает ~3.3 ГБ весов)...")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    dim = model.get_sentence_embedding_dimension()
    print(f"[embedder] Модель загружена, размерность вектора: {dim}")
    print(f"[embedder] Загружаю sparse-модель {SPARSE_MODEL_NAME} ({SPARSE_LANGUAGE}, avg_len={SPARSE_AVG_LEN:.0f})...")
    sparse_model = SparseTextEmbedding(
        model_name=SPARSE_MODEL_NAME,
        language=SPARSE_LANGUAGE,
        avg_len=SPARSE_AVG_LEN,
        cache_dir=CACHE_DIR,
    )
    print("[embedder] Sparse-модель готова.")
    yield
    print("[embedder] Останавливаюсь.")


app = FastAPI(
    title="Embedder", description="Сервис эмбеддингов FRIDA и BM25 для поиска по базе знаний", lifespan=lifespan
)


class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="Тексты для эмбеддинга (без префиксов задач)")
    task: Literal["search_document", "search_query", "paraphrase"]


class EmbeddingResponse(BaseModel):
    embeddings: list[list[float]]


class SparseEmbeddingRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="Тексты для sparse-эмбеддинга BM25")


class SparseEmbeddingItem(BaseModel):
    indices: list[int]
    values: list[float]


class SparseEmbeddingResponse(BaseModel):
    sparse: list[SparseEmbeddingItem]


@app.get("/health")
def health() -> dict:
    if model is None:
        return {
            "status": "loading",
            "model": MODEL_NAME,
            "device": DEVICE,
            "sparse_model": SPARSE_MODEL_NAME,
        }
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
        "dim": model.get_sentence_embedding_dimension(),
        "sparse_model": SPARSE_MODEL_NAME,
    }


@app.post("/embeddings", response_model=EmbeddingResponse)
def embeddings(request: EmbeddingRequest) -> EmbeddingResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Модель ещё загружается")
    if len(request.texts) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=422, detail=f"Не больше {MAX_BATCH_SIZE} текстов за запрос")
    if any(not text.strip() for text in request.texts):
        raise HTTPException(status_code=422, detail="Пустые тексты в запросе")

    prefix = TASK_PREFIXES[request.task]
    prefixed = [f"{prefix}{text}" for text in request.texts]
    vectors = model.encode(prefixed, convert_to_tensor=False)
    return EmbeddingResponse(embeddings=[vector.tolist() for vector in vectors])


@app.post("/sparse_embeddings", response_model=SparseEmbeddingResponse)
def sparse_embeddings(request: SparseEmbeddingRequest) -> SparseEmbeddingResponse:
    """Sparse-векторы BM25 для гибридного поиска.

    Запрос из одних стоп-слов даёт пустой вектор (indices=[]) — это валидный
    ответ, а не ошибка: клиент ядра в этом случае ищет только по dense-каналу.
    """
    if sparse_model is None:
        raise HTTPException(status_code=503, detail="Sparse-модель ещё загружается")
    if len(request.texts) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=422, detail=f"Не больше {MAX_BATCH_SIZE} текстов за запрос")
    if any(not text.strip() for text in request.texts):
        raise HTTPException(status_code=422, detail="Пустые тексты в запросе")

    result = []
    for embedding in sparse_model.embed(request.texts):
        result.append(
            SparseEmbeddingItem(
                indices=[int(index) for index in embedding.indices],
                values=[float(value) for value in embedding.values],
            )
        )
    return SparseEmbeddingResponse(sparse=result)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8100)
