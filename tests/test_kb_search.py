"""Тесты чистой логики ядра: RRF-слияние, порог «нет в базе», сборка выдачи,
multi-query агрегация.

Сервисы (embedder, qdrant) не участвуют — только детерминированные функции,
поэтому тесты быстрые и не требуют поднятых контейнеров.
"""

import pytest
from qdrant_client.models import ScoredPoint

import retrieval.kb_search as kb_search
from retrieval.kb_search import aggregate_variants, apply_refusal_threshold, assemble_chunks, fuse_rrf
from retrieval.schemas import RetrievedChunk


@pytest.fixture(autouse=True)
def _pin_aggregation_constants(monkeypatch: pytest.MonkeyPatch):
    """Фиксирует пороги агрегации: значения из окружения (RETRIEVAL_* из .env,
    который теперь загружают make-цели) не должны менять ожидания тестов."""
    monkeypatch.setattr(kb_search, "MIN_ABSOLUTE_SCORE", 0.4)
    monkeypatch.setattr(kb_search, "VOTE_BOOST", 0.05)
    monkeypatch.setattr(kb_search, "THRESHOLD_RATIO", 0.8)


def _point(chunk_id: str, score: float) -> ScoredPoint:
    """Точка одного из каналов: score — косинус (dense) или BM25 (sparse),
    в RRF-слиянии участвует только позиция в списке."""
    return ScoredPoint(
        id=f"00000000-0000-0000-0000-{chunk_id.zfill(12)}",
        version=1,
        score=score,
        payload={
            "chunk_id": chunk_id,
            "text": "текст фрагмента",
            "article_title": "Статья",
            "heading": "Раздел",
            "source_file": "article.md",
        },
    )


def _chunk(chunk_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, text="текст", article_title="Статья", heading="Раздел", source_file="a.md", score=score
    )


def _ids(fused) -> list[str]:
    return [c.point.payload["chunk_id"] for c in fused]


class TestFuseRRF:
    def test_both_channels_sum_ranks(self):
        dense = [_point("alpha", 0.7), _point("beta", 0.5)]
        sparse = [_point("beta", 10.0), _point("gamma", 8.0)]
        # beta в обоих каналах (1/61 + 1/60), alpha только dense (1/60),
        # gamma только sparse (1/61) — alpha обгоняет gamma по тай-брейку величины вклада.
        assert _ids(fuse_rrf(dense, sparse, k=60)) == ["beta", "alpha", "gamma"]

    def test_dense_score_from_dense_channel(self):
        fused = fuse_rrf([_point("alpha", 0.7)], [_point("alpha", 10.0)], k=60)
        assert fused[0].dense_score == 0.7

    def test_sparse_only_keeps_zero_dense_score(self):
        fused = fuse_rrf([_point("alpha", 0.7)], [_point("beta", 10.0)], k=60)
        by_id = {c.point.payload["chunk_id"]: c for c in fused}
        assert by_id["beta"].dense_score == 0.0
        assert by_id["alpha"].dense_score == 0.7

    def test_empty_channels(self):
        assert fuse_rrf([], []) == []

    def test_equal_scores_tiebreak_by_chunk_id(self):
        # Оба кандидата — первые места своих каналов: баллы равны 1/60.
        fused = fuse_rrf([_point("beta", 0.7)], [_point("alpha", 9.0)], k=60)
        assert _ids(fused) == ["alpha", "beta"]

    def test_k_controls_top_rank_dominance(self):
        # x — устойчивый середняк (4-е место в обоих каналах), y и z0 —
        # «счастливые» первые места по одному каналу (поровну 1/k, порядок
        # между ними решает тай-брейк по id). k=2: верхушка из одиночных
        # первых мест, x лишь третий (2/5 = 0.4). k=60: согласие каналов
        # выводит x вперёд (2/63 ≈ 0.032 против 1/60 ≈ 0.017).
        dense = [_point("z0", 0.1), _point("f1", 0.1), _point("f2", 0.1), _point("x", 0.6)]
        sparse = [_point("y", 9.0), _point("s1", 8.0), _point("s2", 7.0), _point("x", 6.0)]
        assert _ids(fuse_rrf(dense, sparse, k=2)[:3]) == ["y", "z0", "x"]
        assert _ids(fuse_rrf(dense, sparse, k=60)[:2]) == ["x", "y"]


class TestAssembleChunks:
    def test_rrf_selects_dense_orders(self):
        # Отбор — гибридный: бета попала в выдачу лексикой (RRF-порядок
        # alpha, beta, gamma), множество то же. Порядок показа — по
        # dense-косинусу: score монотонен с позицией.
        dense = [_point("alpha", 0.4), _point("gamma", 0.7)]
        sparse = [_point("beta", 10.0)]
        chunks = assemble_chunks(fuse_rrf(dense, sparse, k=60), limit=3)
        assert [c.chunk_id for c in chunks] == ["gamma", "alpha", "beta"]
        assert [c.score for c in chunks] == [0.7, 0.4, 0.0]

    def test_bm25_noise_sinks_below_gold(self):
        # Сценарий dirty-замера: BM25 поднял шум на первое место слияния,
        # но у эталона выше dense-косинус — показ возвращает эталон наверх,
        # шум не занимает верх контекста.
        dense = [_point("gold", 0.647), _point("noise", 0.4)]
        sparse = [_point("noise", 10.0)]
        chunks = assemble_chunks(fuse_rrf(dense, sparse, k=60), limit=2)
        assert [c.chunk_id for c in chunks] == ["gold", "noise"]

    def test_cuts_to_limit(self):
        dense = [_point(f"c{i:02d}", 0.5 - i * 0.01) for i in range(8)]
        assert len(assemble_chunks(fuse_rrf(dense, [], k=60), limit=3)) == 3

    def test_dense_scores_rounded(self):
        chunks = assemble_chunks(fuse_rrf([_point("alpha", 0.123456789)], [], k=60), limit=5)
        assert chunks[0].score == 0.123457


class TestRefusalThreshold:
    def test_all_below_threshold_refuses(self):
        # Лучший dense-косинус пула ниже порога — запрос целиком мимо базы:
        # отказ (пустой список), как и обещает tool-схема.
        fused = fuse_rrf([_point("alpha", 0.1)], [], k=60)
        assert apply_refusal_threshold(fused, 0.4) == []

    def test_threshold_is_inclusive(self):
        # Ровно на пороге запрос считается «в базе»: отказ по < min_score.
        fused = fuse_rrf([_point("alpha", 0.4)], [], k=60)
        assert [c.point.payload["chunk_id"] for c in apply_refusal_threshold(fused, 0.4)] == ["alpha"]

    def test_weak_fragment_survives_strong_leader(self):
        # Мульти-интентный вопрос: лидер выше порога, второй эталон ниже —
        # оба остаются. Порог решает по запросу, а не по каждому фрагменту:
        # per-fragment отсечение теряло второй эталон (cp2-28/29/34 замера).
        fused = fuse_rrf([_point("leader", 0.43), _point("second", 0.386)], [], k=60)
        assert [c.point.payload["chunk_id"] for c in apply_refusal_threshold(fused, 0.4)] == ["leader", "second"]

    def test_weak_above_strong_by_rrf_stays_in_place(self):
        # Отказ не подменяется отсечением: лексический шум (0.275, поднят
        # BM25 на первое место) остаётся выше семантически сильного эталона
        # (0.567), если запрос «в базе» (сценарий cp2-25 замера).
        dense = [_point("noise", 0.275), _point("gold", 0.567)]
        fused = fuse_rrf(dense, [_point("noise", 10.0)], k=60)
        result = apply_refusal_threshold(fused, 0.4)
        assert [c.point.payload["chunk_id"] for c in result] == ["noise", "gold"]

    def test_sparse_only_candidates_dropped_from_answer(self):
        # Кандидат только из sparse-канала (dense_score=0.0) не попадает в
        # выдачу: score обязан лежать на шкале dense-косинуса, а 0.0 не
        # поднимает максимум пула.
        fused = fuse_rrf([_point("alpha", 0.65)], [_point("beta", 10.0)], k=60)
        assert [c.point.payload["chunk_id"] for c in apply_refusal_threshold(fused, 0.4)] == ["alpha"]

    def test_empty_pool_refuses(self):
        assert apply_refusal_threshold([], 0.4) == []


class TestAggregateVariants:
    def test_dedup_keeps_max_score_and_boosts(self):
        variant_1 = [_chunk("return", 0.6), _chunk("delivery", 0.5)]
        variant_2 = [_chunk("return", 0.62), _chunk("lost", 0.45)]
        result = aggregate_variants([variant_1, variant_2], limit=5)
        # return: max 0.62 + буст 0.05 = 0.67; lost: 0.45 ниже порога
        # max(0.62 * 0.8, 0.4) = 0.496 и отсечён.
        assert [chunk.chunk_id for chunk in result] == ["return", "delivery"]
        assert result[0].score == 0.67
        assert result[1].score == 0.5

    def test_threshold_drops_weak_results(self):
        # «Нет в базе»: порог max(0.15 * 0.8, 0.4) = 0.4 — всё отсекается.
        assert aggregate_variants([[_chunk("a", 0.15)], [_chunk("b", 0.12)]], limit=5) == []

    def test_limit_cut(self):
        variant = [_chunk(f"c{i}", 0.6 - i * 0.01) for i in range(7)]
        assert len(aggregate_variants([variant], limit=3)) == 3
