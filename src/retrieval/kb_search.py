"""Загрузка и нарезка базы знаний «Витрина» и публичный поиск search_kb.

Формат базы описан в data/kb/README.md: статья — один markdown-файл,
фрагмент = раздел `##` со стабильным id в фигурных скобках ({#return-period}).
Тестовый набор ссылается на фрагменты по этим id, поэтому нарезка не должна
менять их без согласования с эталонами.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from qdrant_client.models import ScoredPoint

from retrieval.embedder import EmbedderClient
from retrieval.qdrant_store import COLLECTION_NAME, fetch_dense_scores, get_client, search_hybrid
from retrieval.schemas import DEFAULT_TOP_K, MAX_TOP_K, RetrievedChunk, SearchKBRequest

# Заголовок раздела с якорем в конце строки: "## Срок возврата товара {#return-period}"
_HEADING_RE = re.compile(r"^##\s+(.+?)\s+\{#([a-z0-9-]+)\}\s*$")
_ARTICLE_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")

# Пороги multi-query агрегации: как в проекте churn_copilot (services/agent_service/src/core/rag.py).
# Смысл: чанк, найденный несколькими вариантами запроса, получает буст,
# а всё, что заметно хуже лучшего результата, отсекается.
MIN_ABSOLUTE_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.4"))
VOTE_BOOST = float(os.getenv("RETRIEVAL_VOTE_BOOST", "0.05"))
THRESHOLD_RATIO = float(os.getenv("RETRIEVAL_THRESHOLD_RATIO", "0.8"))

# Глубина выборки каждого канала гибридного поиска (dense и sparse) и размер
# пула RRF-слияния: слияние ранжирует объединённую выдачу, из неё берётся топ-k.
CHANNEL_LIMIT = int(os.getenv("RETRIEVAL_CHANNEL_LIMIT", "24"))


@dataclass(frozen=True)
class Chunk:
    """Фрагмент базы знаний до эмбеддинга (без score)."""

    chunk_id: str
    text: str
    article_title: str
    heading: str
    source_file: str

    @property
    def index_text(self) -> str:
        """Текст, который идёт в эмбеддинг: название статьи + заголовок раздела + текст.

        Заголовок часто содержит главные слова вопроса («Отмена подписки»),
        поэтому он участвует в поиске (см. data/kb/README.md).
        """
        return f"{self.article_title}\n{self.heading}\n{self.text}"


def _default_kb_dir() -> Path:
    """Каталог базы знаний: KB_DIR из env, по умолчанию — data/kb в корне репозитория.

    Путь по умолчанию считается от файла модуля, поэтому работает из любого
    текущего каталога (CLI, eval); в контейнере indexer KB_DIR задаёт compose.
    """
    env_dir = os.getenv("KB_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[2] / "data" / "kb"


def load_chunks(kb_dir: Path | None = None) -> list[Chunk]:
    """Читает markdown-статьи и режет их на фрагменты по разделам `##`.

    Fail-fast на любом отклонении от формата: дубликат id или раздел без
    якоря означают ошибку в корпусе, а не повод молча потерять фрагмент.
    """
    directory = kb_dir or _default_kb_dir()
    chunks: list[Chunk] = []
    seen_ids: set[str] = set()

    for path in sorted(directory.glob("*.md")):
        if path.name == "README.md":
            # README описывает формат и содержит примеры заголовков с якорями —
            # это документация, а не статья: в корпус она не попадает.
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        article_title = ""
        sections: list[dict] = []
        current: dict | None = None

        for line in lines:
            if not article_title and current is None:
                title_match = _ARTICLE_TITLE_RE.match(line)
                if title_match:
                    article_title = title_match.group(1).strip()
                    continue

            heading_match = _HEADING_RE.match(line)
            if heading_match:
                if current is not None:
                    sections.append(current)
                current = {
                    "chunk_id": heading_match.group(2),
                    "heading": heading_match.group(1).strip(),
                    "text": "",
                    "article_title": article_title,
                }
            elif current is not None and line.strip():
                # Пустые строки между абзацами не переносим: фрагмент — 1–3 предложения.
                current["text"] = f"{current['text']} {line.strip()}".strip()

        if current is not None:
            sections.append(current)

        for section in sections:
            chunk = Chunk(source_file=path.name, **section)
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Дубликат id фрагмента {chunk.chunk_id!r} ({path.name})")
            seen_ids.add(chunk.chunk_id)
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"В {directory} не найдено ни одного фрагмента — проверьте KB_DIR и формат статей")
    return chunks


def search_kb(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    embedder: EmbedderClient | None = None,
    collection: str = COLLECTION_NAME,
) -> list[RetrievedChunk]:
    """Публичный вход компонента: запрос → топ-k фрагментов с оценками.

    Гибридный поиск: dense-канал (FRIDA) плюс sparse-канал (BM25), слияние
    RRF на стороне Qdrant. Порядок выдачи — гибридный (по RRF), score —
    dense-косинус, то есть семантическая уверенность на привычной шкале
    (см. assemble_chunks). Детерминирован: точный поиск в обоих каналах и
    тай-брейк по id дают одинаковую выдачу для одинакового запроса.
    Аргументы валидируются той же моделью, из которой собрана JSON-схема
    инструмента агента, — форма вызова совпадает с будущим tool calling.
    """
    request = SearchKBRequest(query=query, top_k=min(top_k, MAX_TOP_K))
    client = embedder or EmbedderClient()
    return _fetch_hybrid(request.query, request.top_k, client, collection)


def _fetch_hybrid(query: str, limit: int, embedder: EmbedderClient, collection: str) -> list[RetrievedChunk]:
    """Гибридная выборка по одному запросу.

    Оба канала (dense и sparse) ищутся с запасом channel_limit, Qdrant сливает
    их через RRF, для кандидатов слияния досчитывается dense-косинус, итог
    режется до limit. channel_limit не меньше CHANNEL_LIMIT, чтобы слияние
    работало по репрезентативному пулу даже при маленьком limit."""
    dense_vector = embedder.get_embeddings([query], "search_query")[0]
    sparse_vector = embedder.get_sparse_embeddings([query])[0]
    qdrant = get_client()
    try:
        channel_limit = max(limit, CHANNEL_LIMIT)
        fused = search_hybrid(
            dense_vector, sparse_vector, channel_limit=channel_limit, collection=collection, client=qdrant
        )
        if not fused:
            return []
        dense_scores = fetch_dense_scores(
            [str(point.id) for point in fused], dense_vector, collection=collection, client=qdrant
        )
        return assemble_chunks(fused, dense_scores, limit)
    finally:
        qdrant.close()


def assemble_chunks(fused: list[ScoredPoint], dense_scores: dict[str, float], limit: int) -> list[RetrievedChunk]:
    """Собирает RetrievedChunk из пула RRF-слияния (чистая функция — под тесты).

    Порядок — по RRF-score, при равенстве — по chunk_id (детерминизм).
    score фрагмента — честный dense-косинус из dense_scores: он означает
    «насколько запрос семантически близок к фрагменту», поэтому может не быть
    монотонным вместе с гибридным порядком (лексическое совпадение поднимает
    фрагмент выше его семантической уверенности). Кандидат без dense-вектора
    получает 0.0 — порог отсечения такой фрагмент отфильтрует."""
    ordered = sorted(fused, key=lambda point: (-point.score, (point.payload or {}).get("chunk_id", str(point.id))))
    chunks = []
    for point in ordered[:limit]:
        chunk = _to_chunk(point)
        chunks.append(chunk.model_copy(update={"score": round(dense_scores.get(chunk.chunk_id, 0.0), 6)}))
    return chunks


def search_kb_multi(
    query_variants: list[str],
    limit: int = DEFAULT_TOP_K,
    *,
    embedder: EmbedderClient | None = None,
    collection: str = COLLECTION_NAME,
) -> list[RetrievedChunk]:
    """Multi-query поиск: несколько формулировок одного вопроса → одна выдача.

    Каждый вариант ищет гибридно (_fetch_hybrid), дальше механика из
    churn_copilot: результаты дедуплицируются по id фрагмента (остаётся
    лучший score), фрагмент, найденный несколькими вариантами, получает буст
    VOTE_BOOST за каждое дополнительное совпадение, выдача отсекается
    адаптивным порогом от лучшего результата. Детерминирован при фиксированном
    списке вариантов; сами варианты позже генерирует агент (LLM), ядро только
    агрегирует.
    """
    if not query_variants:
        return []
    client = embedder or EmbedderClient()

    fetch_limit = min(DEFAULT_TOP_K * len(query_variants), 50)
    chunk_lists = [_fetch_hybrid(variant, fetch_limit, client, collection) for variant in query_variants]
    return aggregate_variants(chunk_lists, limit)


def aggregate_variants(chunk_lists: list[list[RetrievedChunk]], limit: int) -> list[RetrievedChunk]:
    """Агрегация multi-query без обращений к сервисам (чистая функция — под тесты)."""
    # Дедупликация по id: у фрагмента остаётся максимальный score и число совпадений.
    aggregated: dict[str, dict] = {}
    for chunks in chunk_lists:
        for chunk in chunks:
            entry = aggregated.get(chunk.chunk_id)
            if entry is None:
                aggregated[chunk.chunk_id] = {"chunk": chunk, "max_score": chunk.score, "hits": 1}
            else:
                if chunk.score > entry["max_score"]:
                    entry["max_score"] = chunk.score
                    entry["chunk"] = chunk
                entry["hits"] += 1

    if not aggregated:
        return []

    top_score = max(entry["max_score"] for entry in aggregated.values())
    threshold = max(top_score * THRESHOLD_RATIO, MIN_ABSOLUTE_SCORE)
    candidates = [
        {
            "entry": entry,
            "boosted": entry["max_score"] + (entry["hits"] - 1) * VOTE_BOOST,
        }
        for entry in aggregated.values()
        if entry["max_score"] >= threshold
    ]
    # Тай-брейк по id: равные бустенные скоры не зависят от порядка словаря.
    candidates.sort(key=lambda item: (-item["boosted"], item["entry"]["chunk"].chunk_id))

    results = []
    for item in candidates[:limit]:
        chunk = item["entry"]["chunk"]
        # В score отдаём бустенный итог: порядок выдачи совпадает с сортировкой.
        results.append(chunk.model_copy(update={"score": round(item["boosted"], 6)}))
    return results


def _to_chunk(point: ScoredPoint) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        chunk_id=payload.get("chunk_id", str(point.id)),
        text=payload.get("text", ""),
        article_title=payload.get("article_title", ""),
        heading=payload.get("heading", ""),
        source_file=payload.get("source_file", ""),
        score=round(point.score, 6),
    )


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Форматирует выдачу так, как её увидит модель как результат инструмента.

    Это то самое содержимое, которое будущая обёртка агента вернёт в контекст
    LLM; CLI печатает его командой tool-result для проверки без модели.
    """
    if not chunks:
        return "По базе знаний правил ничего не найдено."
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Фрагмент {i}] {chunk.article_title} — {chunk.heading} (score: {chunk.score:.4f})\n"
            f"источник: data/kb/{chunk.source_file}, id: {chunk.chunk_id}\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)
