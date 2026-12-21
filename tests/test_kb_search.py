"""Тесты чистой логики ядра: RRF-слияние, порог «нет в базе», сборка выдачи,
multi-query агрегация.

Сервисы (embedder, qdrant) не участвуют — только детерминированные функции,
поэтому тесты быстрые и не требуют поднятых контейнеров.
"""

import pytest
from qdrant_client.models import ScoredPoint

import retrieval.kb_search as kb_search
from retrieval.kb_search import aggregate_variants, assemble_chunks, cut_by_min_score, fuse_rrf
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
    def test_score_is_dense_cosine_not_rrf(self):
        # Порядок гибридный (по RRF), score — dense-косинус: не обязан
        # убывать вместе с порядком.
        dense = [_point("alpha", 0.4), _point("gamma", 0.7)]
        sparse = [_point("beta", 10.0)]
        chunks = assemble_chunks(fuse_rrf(dense, sparse, k=60), limit=3)
        assert [c.chunk_id for c in chunks] == ["alpha", "beta", "gamma"]
        assert [c.score for c in chunks] == [0.4, 0.0, 0.7]

    def test_cuts_to_limit(self):
        dense = [_point(f"c{i:02d}", 0.5 - i * 0.01) for i in range(8)]
        assert len(assemble_chunks(fuse_rrf(dense, [], k=60), limit=3)) == 3

    def test_dense_scores_rounded(self):
        chunks = assemble_chunks(fuse_rrf([_point("alpha", 0.123456789)], [], k=60), limit=5)
        assert chunks[0].score == 0.123457


class TestCutByMinScore:
    def test_drops_below_threshold(self):
        # Порог режет пул до порезки top_k: alpha остаётся, beta (косинус ниже
        # порога, даже если RRF поднял его выше) уходит.
        fused = fuse_rrf([_point("alpha", 0.65)], [_point("beta", 10.0)], k=60)
        assert [c.point.payload["chunk_id"] for c in cut_by_min_score(fused, 0.4)] == ["alpha"]

    def test_threshold_is_inclusive(self):
        # Ровно на пороге кандидат остаётся: отсечение по >= min_score.
        fused = fuse_rrf([_point("alpha", 0.4)], [], k=60)
        assert len(cut_by_min_score(fused, 0.4)) == 1

    def test_all_below_returns_empty(self):
        fused = fuse_rrf([_point("alpha", 0.1)], [], k=60)
        assert cut_by_min_score(fused, 0.4) == []

    def test_sparse_only_candidates_dropped(self):
        # Кандидат только из sparse-канала имеет dense_score=0.0 — ниже любого
        # разумного порога «нет в базе».
        fused = fuse_rrf([], [_point("beta", 10.0)], k=60)
        assert cut_by_min_score(fused, 0.4) == []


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
