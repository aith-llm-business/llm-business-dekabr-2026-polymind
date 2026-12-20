"""Тесты чистой логики ядра: сборка гибридной выдачи и multi-query агрегация.

Сервисы (embedder, qdrant) не участвуют — только детерминированные функции,
поэтому тесты быстрые и не требуют поднятых контейнеров.
"""

import math

from qdrant_client.models import ScoredPoint

from retrieval.kb_search import aggregate_variants, assemble_chunks
from retrieval.qdrant_store import cosine_similarity
from retrieval.schemas import RetrievedChunk


def _point(chunk_id: str, score: float) -> ScoredPoint:
    """Кандидат RRF-слияния: score здесь — ранговый балл слияния, не косинус."""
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


class TestCosineSimilarity:
    def test_identical_vectors(self):
        assert math.isclose(cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)

    def test_orthogonal_vectors(self):
        assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_unnormalized_vectors(self):
        # Норма не влияет: (1, 0) и (3, 0) сонаправлены.
        assert math.isclose(cosine_similarity([1.0, 0.0], [3.0, 0.0]), 1.0)

    def test_zero_vector(self):
        assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


class TestAssembleChunks:
    def test_orders_by_rrf_with_id_tiebreak(self):
        fused = [_point("beta", 0.03), _point("alpha", 0.03), _point("gamma", 0.05)]
        chunks = assemble_chunks(fused, {"gamma": 0.4, "alpha": 0.6, "beta": 0.5}, limit=10)
        # Порядок по RRF, при равных баллах — по chunk_id.
        assert [chunk.chunk_id for chunk in chunks] == ["gamma", "alpha", "beta"]

    def test_score_is_dense_cosine_not_rrf(self):
        # Порядок гибридный, score — dense-косинус: может не совпадать с порядком.
        fused = [_point("alpha", 0.05), _point("beta", 0.03)]
        chunks = assemble_chunks(fused, {"alpha": 0.4, "beta": 0.7}, limit=10)
        assert [chunk.chunk_id for chunk in chunks] == ["alpha", "beta"]
        assert [chunk.score for chunk in chunks] == [0.4, 0.7]

    def test_cuts_to_limit(self):
        fused = [_point(f"c{i:02d}", 0.05 - i * 0.001) for i in range(8)]
        dense_scores = {point.payload["chunk_id"]: 0.5 for point in fused}
        assert len(assemble_chunks(fused, dense_scores, limit=3)) == 3

    def test_missing_dense_score_is_zero(self):
        chunks = assemble_chunks([_point("alpha", 0.05)], {}, limit=10)
        assert chunks[0].score == 0.0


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
