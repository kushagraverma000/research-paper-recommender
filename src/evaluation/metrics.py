"""
Offline evaluation metrics for recommendation systems.

Implements:
  - Precision@K  — what fraction of top-K recs are relevant?
  - Recall@K     — what fraction of relevant items are in top-K?
  - NDCG@K       — normalised discounted cumulative gain (position-aware)
  - Hit Rate@K   — did at least one relevant item appear in top-K?

All functions are pure (no side effects), vectorised where possible,
and fully type-annotated. No external ML libraries required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MetricResults:
    """Aggregated evaluation results across all test users/queries."""

    k: int
    precision: float
    recall: float
    ndcg: float
    hit_rate: float
    n_queries: int

    def __str__(self) -> str:
        return (
            f"@{self.k} | "
            f"P={self.precision:.4f}  "
            f"R={self.recall:.4f}  "
            f"NDCG={self.ndcg:.4f}  "
            f"HR={self.hit_rate:.4f}  "
            f"(n={self.n_queries})"
        )


# ── Per-query metrics ─────────────────────────────────────────────────────────

def precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """Fraction of top-K recommendations that are relevant."""
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    return sum(1 for pid in top_k if pid in relevant) / k


def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant items captured in top-K."""
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    return sum(1 for pid in top_k if pid in relevant) / len(relevant)


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """
    Normalised Discounted Cumulative Gain at K.

    Binary relevance: 1 if paper is relevant, 0 otherwise.
    DCG = Σ rel_i / log2(i+2)  for i in 0..k-1
    IDCG = best possible DCG (all relevant items ranked first)
    NDCG = DCG / IDCG
    """
    top_k = recommended[:k]
    dcg = sum(
        (1.0 / math.log2(rank + 2))
        for rank, pid in enumerate(top_k)
        if pid in relevant
    )
    # Ideal: min(|relevant|, k) items at top ranks
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """1 if any relevant item appears in top-K, else 0."""
    return float(any(pid in relevant for pid in recommended[:k]))


# ── Aggregate across queries ──────────────────────────────────────────────────

def evaluate(
    predictions: list[list[str]],
    ground_truth: list[set[str]],
    k: int,
) -> MetricResults:
    """
    Compute aggregated metrics over all queries.

    Args:
        predictions:  List of ranked paper IDs per query (output of recommender).
        ground_truth: List of relevant paper ID sets per query (held-out test set).
        k:            Cut-off rank.

    Returns:
        MetricResults with mean values across all queries.
    """
    assert len(predictions) == len(ground_truth), (
        "predictions and ground_truth must have the same length"
    )

    precisions, recalls, ndcgs, hits = [], [], [], []

    for recs, relevant in zip(predictions, ground_truth):
        if not relevant:
            continue
        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))
        ndcgs.append(ndcg_at_k(recs, relevant, k))
        hits.append(hit_rate_at_k(recs, relevant, k))

    n = len(precisions)
    return MetricResults(
        k=k,
        precision=float(np.mean(precisions)) if precisions else 0.0,
        recall=float(np.mean(recalls)) if recalls else 0.0,
        ndcg=float(np.mean(ndcgs)) if ndcgs else 0.0,
        hit_rate=float(np.mean(hits)) if hits else 0.0,
        n_queries=n,
    )


def evaluate_multi_k(
    predictions: list[list[str]],
    ground_truth: list[set[str]],
    k_values: list[int],
) -> list[MetricResults]:
    """
    Evaluate at multiple K values in one pass.

    Args:
        predictions:  Ranked recommendation lists.
        ground_truth: Ground truth relevant sets.
        k_values:     List of cut-off ranks, e.g. [5, 10, 20].

    Returns:
        List of MetricResults, one per K.
    """
    return [evaluate(predictions, ground_truth, k) for k in k_values]