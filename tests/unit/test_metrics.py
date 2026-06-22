"""
Unit tests for src/evaluation/metrics.py.

Tests cover: happy path, edge cases (empty results, empty relevant set,
partial overlap), and the aggregate evaluate() / evaluate_multi_k() functions.
All tests are pure — no DB, no model, no IO.
"""

from __future__ import annotations

import math

import pytest

from src.evaluation.metrics import (
    MetricResults,
    evaluate,
    evaluate_multi_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

RECOMMENDED = ["p1", "p2", "p3", "p4", "p5"]
RELEVANT = {"p1", "p3", "p5"}       # 3 of 5 top recs are relevant


# ── precision_at_k ────────────────────────────────────────────────────────────

class TestPrecisionAtK:
    def test_perfect(self) -> None:
        assert precision_at_k(["a", "b", "c"], {"a", "b", "c"}, k=3) == 1.0

    def test_zero(self) -> None:
        assert precision_at_k(["a", "b", "c"], {"x", "y"}, k=3) == 0.0

    def test_partial(self) -> None:
        result = precision_at_k(RECOMMENDED, RELEVANT, k=5)
        assert result == pytest.approx(3 / 5)

    def test_k_smaller_than_list(self) -> None:
        # Only look at first 2 — p1 is relevant, p2 is not
        result = precision_at_k(RECOMMENDED, RELEVANT, k=2)
        assert result == pytest.approx(1 / 2)

    def test_empty_recommendations(self) -> None:
        assert precision_at_k([], {"a"}, k=5) == 0.0

    def test_empty_relevant_set(self) -> None:
        # Relevant is empty — precision is still computed (no relevant items to hit)
        assert precision_at_k(["a", "b"], set(), k=2) == 0.0


# ── recall_at_k ───────────────────────────────────────────────────────────────

class TestRecallAtK:
    def test_perfect(self) -> None:
        assert recall_at_k(["a", "b", "c"], {"a", "b", "c"}, k=3) == 1.0

    def test_zero(self) -> None:
        assert recall_at_k(["a", "b"], {"x"}, k=2) == 0.0

    def test_partial(self) -> None:
        # 3 relevant in top-5 out of 3 total relevant → recall = 1.0
        assert recall_at_k(RECOMMENDED, RELEVANT, k=5) == pytest.approx(1.0)

    def test_recall_at_k_less_than_all_relevant(self) -> None:
        # Only look at first 2: p1 is relevant (1 of 3) → recall = 1/3
        result = recall_at_k(RECOMMENDED, RELEVANT, k=2)
        assert result == pytest.approx(1 / 3)

    def test_empty_relevant_returns_zero(self) -> None:
        assert recall_at_k(["a"], set(), k=1) == 0.0


# ── ndcg_at_k ─────────────────────────────────────────────────────────────────

class TestNdcgAtK:
    def test_perfect_ranking(self) -> None:
        # All relevant items at top positions → NDCG = 1.0
        assert ndcg_at_k(["a", "b", "c"], {"a", "b", "c"}, k=3) == pytest.approx(1.0)

    def test_zero_relevance(self) -> None:
        assert ndcg_at_k(["a", "b"], {"x"}, k=2) == 0.0

    def test_position_matters(self) -> None:
        # Single relevant item — ranks 1 vs rank 2 should give different NDCG
        ndcg_rank1 = ndcg_at_k(["a", "b"], {"a"}, k=2)
        ndcg_rank2 = ndcg_at_k(["b", "a"], {"a"}, k=2)
        assert ndcg_rank1 > ndcg_rank2

    def test_ndcg_between_zero_and_one(self) -> None:
        result = ndcg_at_k(RECOMMENDED, RELEVANT, k=5)
        assert 0.0 <= result <= 1.0

    def test_empty_recommendations(self) -> None:
        assert ndcg_at_k([], {"a"}, k=5) == 0.0

    def test_known_value(self) -> None:
        # p1 at rank 0 → DCG = 1/log2(2) = 1.0
        # p3 at rank 2 → DCG += 1/log2(4) = 0.5
        # p5 at rank 4 → DCG += 1/log2(6) ≈ 0.387
        # IDCG (3 items at ranks 0,1,2) = 1 + 1/log2(3) + 1/log2(4) ≈ 2.131
        dcg = 1.0 + 1 / math.log2(4) + 1 / math.log2(6)
        idcg = 1.0 + 1 / math.log2(3) + 1 / math.log2(4)
        expected = dcg / idcg
        result = ndcg_at_k(RECOMMENDED, RELEVANT, k=5)
        assert result == pytest.approx(expected, rel=1e-5)


# ── hit_rate_at_k ─────────────────────────────────────────────────────────────

class TestHitRateAtK:
    def test_hit(self) -> None:
        assert hit_rate_at_k(["a", "b", "c"], {"c"}, k=3) == 1.0

    def test_miss(self) -> None:
        assert hit_rate_at_k(["a", "b"], {"x"}, k=2) == 0.0

    def test_relevant_outside_k(self) -> None:
        # "c" is relevant but appears at rank 3, k=2 → miss
        assert hit_rate_at_k(["a", "b", "c"], {"c"}, k=2) == 0.0


# ── evaluate (aggregate) ──────────────────────────────────────────────────────

class TestEvaluate:
    def test_returns_metric_results(self) -> None:
        result = evaluate([["a", "b"]], [{"a"}], k=2)
        assert isinstance(result, MetricResults)
        assert result.k == 2
        assert result.n_queries == 1

    def test_perfect_system(self) -> None:
        preds = [["a", "b", "c"]] * 3
        gt = [{"a", "b", "c"}] * 3
        result = evaluate(preds, gt, k=3)
        assert result.precision == pytest.approx(1.0)
        assert result.recall == pytest.approx(1.0)
        assert result.ndcg == pytest.approx(1.0)
        assert result.hit_rate == pytest.approx(1.0)

    def test_skips_empty_relevant(self) -> None:
        preds = [["a"], ["b"]]
        gt = [{"a"}, set()]         # second query has no relevant items → skip
        result = evaluate(preds, gt, k=1)
        assert result.n_queries == 1  # only 1 counted

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(AssertionError):
            evaluate([["a"]], [{"a"}, {"b"}], k=1)

    def test_mean_is_correct(self) -> None:
        # User 1: precision=1.0 (a relevant at rank 1)
        # User 2: precision=0.0 (no relevant in top-1)
        preds = [["a"], ["b"]]
        gt = [{"a"}, {"x"}]
        result = evaluate(preds, gt, k=1)
        assert result.precision == pytest.approx(0.5)


# ── evaluate_multi_k ─────────────────────────────────────────────────────────

class TestEvaluateMultiK:
    def test_returns_one_result_per_k(self) -> None:
        preds = [["a", "b", "c"]]
        gt = [{"a"}]
        results = evaluate_multi_k(preds, gt, k_values=[1, 5, 10])
        assert len(results) == 3
        assert [r.k for r in results] == [1, 5, 10]

    def test_higher_k_recall_nondecreasing(self) -> None:
        # Recall can only stay the same or increase as K grows
        preds = [["a", "b", "c", "d", "e"]]
        gt = [{"c", "e"}]
        results = evaluate_multi_k(preds, gt, k_values=[1, 3, 5])
        recalls = [r.recall for r in results]
        assert recalls == sorted(recalls)