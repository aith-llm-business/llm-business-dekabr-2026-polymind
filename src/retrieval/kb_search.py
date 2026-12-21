"""Загрузка и нарезка базы знаний «Витрина» и публичный поиск search_kb.

Формат базы описан в data/kb/README.md: статья — один markdown-файл,
фрагмент = раздел `##` со стабильным id в фигурных скобках ({#return-period}).
Тестовый набор ссылается на фрагменты по этим id, поэтому нарезка не должна
менять их без согласования с эталонами.
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from qdrant_client.models import ScoredPoint, SparseVector

from retrieval.embedder import EmbedderClient
from retrieval.qdrant_store import COLLECTION_NAME, get_client, search_dense, search_sparse
from retrieval.schemas import DEFAULT_TOP_K, MAX_TOP_K, RetrievedChunk, SearchKBRequest

# Заголовок раздела с якорем в конце строки: "## Срок возврата товара {#return-period}"
_HEADING_RE = re.compile(r"^##\s+(.+?)\s+\{#([a-z0-9-]+)\}\s*$")
_ARTICLE_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")

# Порог «нет в базе» (RETRIEVAL_MIN_SCORE): отказ «информации в базе нет»,
# когда лучший dense-косинус пула слияния ниже порога. Score живёт на шкале
# семантической уверенности, а не гибридного порядка (см. assemble_chunks).
# Работает в двух местах: отказной порог search_kb и нижняя граница
# адаптивного порога multi-query агрегации (aggregate_variants): чанк,
# найденный несколькими вариантами запроса, получает буст, а всё, что
# заметно хуже лучшего результата, отсекается.
MIN_ABSOLUTE_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.4"))
VOTE_BOOST = float(os.getenv("RETRIEVAL_VOTE_BOOST", "0.05"))
THRESHOLD_RATIO = float(os.getenv("RETRIEVAL_THRESHOLD_RATIO", "0.8"))

# Глубина выборки каждого канала гибридного поиска (dense и sparse) и размер
# пула слияния: слияние ранжирует объединённую выдачу, из неё берётся топ-k.
CHANNEL_LIMIT = int(os.getenv("RETRIEVAL_CHANNEL_LIMIT", "24"))

# Константа RRF-слияния: вклад места в списке канала равен 1 / (k + место),
# ранги с нуля. Классическое значение 60 (Cormack et al., 2009) сглаживает
# кривую вклада. Малый k (у серверного Fusion.RRF Qdrant зашито 2) резко
# повышает вес первых мест: одиночный «счастливый» термин из BM25 способен
# обгонять семантически сильных кандидатов.
RRF_K = float(os.getenv("RETRIEVAL_RRF_K", "60"))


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
    """Публичный вход компонента: запрос → до top_k фрагментов с оценками.

    Гибридный поиск: dense-канал (FRIDA) плюс sparse-канал (BM25), слияние
    RRF в ядре (fuse_rrf, константа k — RETRIEVAL_RRF_K). Отбор выдачи —
    гибридный (по RRF): лексическое совпадение помогает фрагменту попасть
    в топ-k; порядок показа и score — по dense-косинусу: верх выдачи —
    семантически самый уверенный кандидат (см. assemble_chunks).
    Детерминирован: точный поиск в обоих каналах и тай-брейк по id дают
    одинаковую выдачу для одинакового запроса.

    Порог «нет в базе» (RETRIEVAL_MIN_SCORE) решает по запросу, а не по
    каждому фрагменту: если лучший dense-косинус пула слияния ниже порога,
    возвращается пустой список — как и обещает tool-схема, это честный отказ
    «информации в базе нет». Если лучший дотянул до порога, запрос «в базе»,
    и топ-k возвращается без отсечения слабых: фрагмент с косинусом ниже
    порога может быть корректным ответом на вторую часть мульти-интентного
    вопроса, per-fragment отсечение теряло такие эталоны. Кандидаты, найденные
    только BM25 (dense_score=0.0, нет семантического подтверждения), в выдачу
    не попадают — score обязан лежать на шкале dense-косинуса.

    Аргументы валидируются той же моделью, из которой собрана JSON-схема
    инструмента агента, — форма вызова совпадает с будущим tool calling.
    """
    request = SearchKBRequest(query=query, top_k=min(top_k, MAX_TOP_K))
    client = embedder or EmbedderClient()
    return _fetch_hybrid(request.query, request.top_k, client, collection, min_score=MIN_ABSOLUTE_SCORE)


def _fetch_hybrid(
    query: str,
    limit: int,
    embedder: EmbedderClient,
    collection: str,
    *,
    min_score: float | None = None,
) -> list[RetrievedChunk]:
    """Гибридная выборка по одному запросу.

    Оба канала (dense и sparse) ищутся с запасом channel_limit, списки
    сливаются RRF (fuse_rrf), итог режется до limit. channel_limit не меньше
    CHANNEL_LIMIT, чтобы слияние работало по репрезентативному пулу даже при
    маленьком limit. Dense-косинус приходит прямо из dense-поиска, отдельный
    запрос за векторами кандидатов не нужен. min_score — отказной порог
    «нет в базе»: None без отказной проверки (так делает multi-query, порог
    применяет агрегация), значение решает отказ по запросу — пусто, если
    лучший dense-косинус пула ниже порога, иначе топ-k без отсечения слабых
    (так делает search_kb)."""
    dense_vector = embedder.get_embeddings([query], "search_query")[0]
    sparse_vector = embedder.get_sparse_embeddings([query])[0]
    channel_limit = max(limit, CHANNEL_LIMIT)
    return _qdrant_hybrid(dense_vector, sparse_vector, channel_limit, limit, collection, min_score=min_score)


def _qdrant_hybrid(
    dense_vector: list[float],
    sparse_vector: SparseVector,
    channel_limit: int,
    limit: int,
    collection: str,
    *,
    min_score: float | None = None,
) -> list[RetrievedChunk]:
    """Гибридный поиск в Qdrant по готовым векторам запроса (qdrant-часть
    выборки, без обращений к embedder). Своё соединение на вызов: вызывается
    и напрямую, и из пула потоков — без разделяемого состояния."""
    qdrant = get_client()
    try:
        dense_points = search_dense(dense_vector, channel_limit, collection=collection, client=qdrant)
        sparse_points = search_sparse(sparse_vector, channel_limit, collection=collection, client=qdrant)
        if not dense_points and not sparse_points:
            return []
        fused = fuse_rrf(dense_points, sparse_points)
        if min_score is not None:
            fused = apply_refusal_threshold(fused, min_score)
            if not fused:
                return []
        return assemble_chunks(fused, limit)
    finally:
        qdrant.close()


@dataclass(frozen=True)
class FusedCandidate:
    """Кандидат слияния: точка с payload, её dense-косинус и RRF-балл."""

    point: ScoredPoint
    dense_score: float
    rrf_score: float


def fuse_rrf(
    dense_points: list[ScoredPoint], sparse_points: list[ScoredPoint], k: float | None = None
) -> list[FusedCandidate]:
    """RRF-слияние двух ранжирующих списков (чистая функция — под тесты).

    Балл кандидата — сумма вкладов 1 / (k + место) по каналам (ранги с нуля);
    значения близости каналов не участвуют, потому что ранги сравнимы между
    каналами, а косинус и BM25-скор имеют разные масштабы. Порядок результата
    — по баллу, при равенстве — по chunk_id (детерминизм); assemble_chunks
    переупорядочивает показ отобранного множества по dense-косинусу, отбор
    остаётся гибридным. Кандидат, найденный
    только sparse, сохраняется с dense_score=0.0: в search_kb он не попадает
    в выдачу (нет dense-подтверждения), в multi-query его отсекает порог
    агрегации."""
    if k is None:
        k = RRF_K
    rrf_scores: dict[str, float] = {}
    dense_by_id: dict[str, ScoredPoint] = {}
    sparse_by_id: dict[str, ScoredPoint] = {}
    for rank, point in enumerate(dense_points):
        point_id = str(point.id)
        rrf_scores[point_id] = rrf_scores.get(point_id, 0.0) + 1.0 / (k + rank)
        dense_by_id[point_id] = point
    for rank, point in enumerate(sparse_points):
        point_id = str(point.id)
        rrf_scores[point_id] = rrf_scores.get(point_id, 0.0) + 1.0 / (k + rank)
        sparse_by_id[point_id] = point

    candidates = []
    for point_id, rrf_score in rrf_scores.items():
        dense_point = dense_by_id.get(point_id)
        candidates.append(
            FusedCandidate(
                point=dense_point or sparse_by_id[point_id],
                dense_score=dense_point.score if dense_point else 0.0,
                rrf_score=rrf_score,
            )
        )
    candidates.sort(key=lambda c: (-c.rrf_score, (c.point.payload or {}).get("chunk_id", str(c.point.id))))
    return candidates


def _candidate_id(candidate: FusedCandidate) -> str:
    """Стабильный id кандидата для тай-брейков сортировок (как в fuse_rrf)."""
    return (candidate.point.payload or {}).get("chunk_id", str(candidate.point.id))


def apply_refusal_threshold(fused: list[FusedCandidate], min_score: float) -> list[FusedCandidate]:
    """Порог «нет в базе» (чистая функция — под тесты): решает по запросу,
    а не по каждому фрагменту. Пустой список означает отказ «информации в
    базе нет» — лучший dense-косинус пула ниже порога, запрос целиком мимо
    базы. Иначе пул возвращается без отсечения слабых: фрагмент ниже порога
    может быть корректным ответом на вторую часть мульти-интентного вопроса.
    Кандидаты без dense-подтверждения (найдены только BM25, dense_score=0.0)
    убираются в любом случае — score выдачи обязан лежать на шкале косинуса,
    а отказной порог они не поднимают (0.0 не влияет на максимум)."""
    if not fused or max(candidate.dense_score for candidate in fused) < min_score:
        return []
    return [candidate for candidate in fused if candidate.dense_score > 0.0]


def assemble_chunks(fused: list[FusedCandidate], limit: int) -> list[RetrievedChunk]:
    """Собирает RetrievedChunk из пула слияния (чистая функция — под тесты).

    Отбор — гибридный: в выдачу идут первые limit кандидатов по RRF-порядку
    fuse_rrf, лексическое совпадение помогает фрагменту попасть в топ-k.
    Порядок показа внутри отобранного множества — по dense-косинусу (тай-брейк
    по id): верх выдачи — семантически самый уверенный кандидат, score
    монотонен с позицией. Лексический шум BM25 с низким косинусом, поднятый
    слиянием наверх, опускается вниз вместо того, чтобы занимать верх
    контекста (регрессия hit@1/MRR на dirty-наборе замера)."""
    selected = sorted(
        fused[:limit],
        key=lambda candidate: (-candidate.dense_score, _candidate_id(candidate)),
    )
    chunks = []
    for candidate in selected:
        chunk = _to_chunk(candidate.point)
        chunks.append(chunk.model_copy(update={"score": round(candidate.dense_score, 6)}))
    return chunks


def search_kb_multi(
    query_variants: list[str],
    limit: int = DEFAULT_TOP_K,
    *,
    embedder: EmbedderClient | None = None,
    collection: str = COLLECTION_NAME,
) -> list[RetrievedChunk]:
    """Multi-query поиск: несколько формулировок одного вопроса → одна выдача.

    Каждый вариант ищет гибридно, дальше агрегация: результаты
    дедуплицируются по id фрагмента (остаётся лучший score),
    фрагмент, найденный несколькими вариантами, получает буст VOTE_BOOST за
    каждое дополнительное совпадение, выдача отсекается адаптивным порогом от
    лучшего результата. Детерминирован при фиксированном списке вариантов;
    сами варианты позже генерирует агент (LLM), ядро только агрегирует.
    """
    if not query_variants:
        return []
    client = embedder or EmbedderClient()

    fetch_limit = min(DEFAULT_TOP_K * len(query_variants), 50)
    # Эмбеддинги всех вариантов — двумя батч-запросами (dense и sparse):
    # HTTP-вызов на каждый вариант растягивал прогон.
    dense_vectors = client.get_embeddings(query_variants, "search_query")
    sparse_vectors = client.get_sparse_embeddings(query_variants)

    channel_limit = max(fetch_limit, CHANNEL_LIMIT)
    # Варианты ищутся параллельно: ядро синхронное, ожидание ответов qdrant
    # перекрывается пулом потоков. Каждый поток ходит своим соединением,
    # map сохраняет порядок вариантов — детерминизм не страдает; сбой любого
    # варианта пробрасывается (fail-fast, как и в последовательном варианте).
    # Порог здесь не применяется: отсечение слабых делает агрегация
    # адаптивным порогом по всем вариантам сразу.
    with ThreadPoolExecutor(max_workers=min(len(query_variants), 8)) as executor:
        chunk_lists = list(
            executor.map(
                lambda vectors: _qdrant_hybrid(vectors[0], vectors[1], channel_limit, fetch_limit, collection),
                zip(dense_vectors, sparse_vectors, strict=True),
            )
        )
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
