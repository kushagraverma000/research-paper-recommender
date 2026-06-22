"""
Hybrid recommendation scorer.

Fuses three complementary signals:
  α · CF score          (collaborative filtering — who interacted with similar papers)
  β · NLP embed score   (SPECTER2 semantic similarity of abstracts)
  γ · Citation score    (Jaccard similarity on co-citation graph neighbours)

All three signals are independently normalised to [0, 1] before fusion
so the weights are interpretable and comparable.

Design: HybridScorer is a stateful singleton loaded once at API startup
and shared across all requests — avoids repeated disk I/O and model reloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from configs.settings import settings
from src.models.cf_model import MatrixFactorisation, load_model
from src.models.faiss_index import FaissIndex


@dataclass(frozen=True)
class Recommendation:
    """Immutable result item returned by the scorer."""

    paper_id: str
    score: float           # final fused score ∈ [0, 1]
    cf_score: float        # collaborative filtering component ∈ [0, 1]
    nlp_score: float       # NLP embedding similarity ∈ [0, 1]
    citation_score: float  # citation graph Jaccard similarity ∈ [0, 1]


# Co-citation neighbour map type: paper_id → set of neighbouring paper_ids
CitationMap = dict[str, set[str]]


class HybridScorer:
    """
    Stateful scorer loaded once at startup.

    Public methods:
        recommend_for_paper(paper_id, top_k)  → paper-to-paper (cold-start safe)
        recommend_for_user(user_id, top_k)    → personalised (all 3 signals)
    """

    def __init__(
        self,
        cf_model: MatrixFactorisation,
        user_map: dict[int, int],
        paper_map: dict[str, int],
        faiss_index: FaissIndex,
        citation_map: CitationMap | None = None,
        alpha: float = settings.fusion_alpha,
        beta: float = settings.fusion_beta,
        gamma: float = settings.fusion_gamma,
    ) -> None:
        self.cf_model = cf_model
        self.user_map = user_map          # db user_id  → CF embedding index
        self.paper_map = paper_map        # paper_id    → CF embedding index
        self.faiss_index = faiss_index
        self.citation_map: CitationMap = citation_map or {}
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        if abs(alpha + beta + gamma - 1.0) > 1e-5:
            raise ValueError(
                f"Fusion weights must sum to 1.0, got α={alpha} β={beta} γ={gamma} "
                f"(sum={alpha + beta + gamma:.4f})"
            )

        self._device = torch.device("cpu")
        self.cf_model.to(self._device).eval()

        logger.info(
            f"HybridScorer ready | α(CF)={alpha} β(NLP)={beta} γ(cite)={gamma} | "
            f"{len(paper_map):,} papers | "
            f"citation_map={len(self.citation_map):,} nodes"
        )

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_disk(
        cls,
        cf_path: Path | None = None,
        index_path: Path | None = None,
        ids_path: Path | None = None,
        citation_map: CitationMap | None = None,
    ) -> "HybridScorer":
        """
        Load all ML artifacts from disk and return a ready HybridScorer.

        Args:
            cf_path:      Path to PyTorch CF model checkpoint (.pt).
            index_path:   Path to FAISS index file (.faiss).
            ids_path:     Path to paper_ids.npy alongside the FAISS index.
            citation_map: Pre-built co-citation map (optional; built by
                          src/features/citation_graph.py).
        """
        cf_path = cf_path or settings.cf_model_path
        index_path = index_path or settings.faiss_index_path
        ids_path = ids_path or (settings.data_dir / "paper_ids.npy")

        cf_model, user_map, paper_map = load_model(cf_path)
        faiss_index = FaissIndex.load(index_path, ids_path)

        return cls(
            cf_model=cf_model,
            user_map=user_map,
            paper_map=paper_map,
            faiss_index=faiss_index,
            citation_map=citation_map,
        )

    # ── Private scoring helpers ───────────────────────────────────────────────

    def _nlp_candidates(
        self,
        paper_id: str,
        top_k: int,
        exclude: set[str],
    ) -> list[dict[str, float]]:
        """FAISS ANN search anchored on a single paper's embedding."""
        vec = self.faiss_index.get_vector(paper_id)
        if vec is None:
            logger.warning(f"No FAISS embedding for paper_id={paper_id!r}")
            return []
        return self.faiss_index.search(vec, top_k=top_k, exclude_ids=exclude)

    def _cf_scores_for_user(self, user_id: int) -> dict[str, float]:
        """
        Score every paper in the CF model's vocabulary for one user.

        Returns:
            Dict mapping paper_id → normalised score ∈ [0, 1].
            Empty dict if user is unknown (cold-start).
        """
        user_idx = self.user_map.get(user_id)
        if user_idx is None:
            return {}

        all_paper_idx = torch.arange(len(self.paper_map), dtype=torch.long)
        with torch.no_grad():
            u_tensor = torch.tensor(user_idx, dtype=torch.long)
            raw: np.ndarray = self.cf_model.paper_scores(u_tensor, all_paper_idx).numpy()

        # Min-max normalise to [0, 1]
        lo, hi = float(raw.min()), float(raw.max())
        normalised = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)

        return {pid: float(normalised[i]) for pid, i in self.paper_map.items()}

    def _citation_score(self, query_id: str, candidate_id: str) -> float:
        """
        Jaccard similarity between the citation neighbourhoods of two papers.

        J(A, B) = |N(A) ∩ N(B)| / |N(A) ∪ N(B)|

        Returns 0.0 if either paper has no citation neighbours or if the
        citation_map was not provided.
        """
        n_a = self.citation_map.get(query_id, set())
        n_b = self.citation_map.get(candidate_id, set())
        union = n_a | n_b
        if not union:
            return 0.0
        return len(n_a & n_b) / len(union)

    # ── Public API ────────────────────────────────────────────────────────────

    def recommend_for_paper(
        self,
        paper_id: str,
        top_k: int = settings.default_top_k,
        exclude_ids: set[str] | None = None,
    ) -> list[Recommendation]:
        """
        Paper-to-paper recommendations using NLP + citation signals.

        Cold-start safe: no user history required.
        The CF branch is omitted because there is no user context.

        Args:
            paper_id:    Semantic Scholar paper ID to use as the query.
            top_k:       Number of recommendations to return.
            exclude_ids: Paper IDs to exclude from results.

        Returns:
            List of Recommendation objects sorted by score descending.
        """
        exclude = (exclude_ids or set()) | {paper_id}

        # Fetch more candidates than needed so we have room after citation re-ranking
        nlp_hits = self._nlp_candidates(paper_id, top_k=top_k * 3, exclude=exclude)
        if not nlp_hits:
            return []

        results: list[Recommendation] = []
        # Normalise the β+γ weights to sum to 1.0 (no CF branch here)
        content_total = self.beta + self.gamma
        w_nlp = self.beta / content_total if content_total > 0 else 1.0
        w_cite = self.gamma / content_total if content_total > 0 else 0.0

        for hit in nlp_hits:
            nlp_s = hit["score"]
            cite_s = self._citation_score(paper_id, hit["paper_id"])
            fused = round(w_nlp * nlp_s + w_cite * cite_s, 4)
            results.append(
                Recommendation(
                    paper_id=hit["paper_id"],
                    score=fused,
                    cf_score=0.0,
                    nlp_score=round(nlp_s, 4),
                    citation_score=round(cite_s, 4),
                )
            )

        return sorted(results, key=lambda r: r.score, reverse=True)[:top_k]

    def recommend_for_user(
        self,
        user_id: int,
        top_k: int = settings.default_top_k,
        seen_paper_ids: set[str] | None = None,
    ) -> list[Recommendation]:
        """
        Personalised recommendations using all three signals (CF + NLP + citation).

        Falls back to an empty list if the user is unknown (cold-start).
        The caller should handle cold-start by falling back to recommend_for_paper()
        on a seed paper collected at signup.

        Args:
            user_id:        Internal integer user ID.
            top_k:          Number of results to return.
            seen_paper_ids: Papers already seen — excluded from results.

        Returns:
            List of Recommendation objects sorted by fused score descending.
        """
        seen = seen_paper_ids or set()
        cf_map = self._cf_scores_for_user(user_id)

        if not cf_map:
            logger.info(f"User {user_id} unknown to CF model — cold start, returning []")
            return []

        # Use the top-scored CF paper as the NLP query anchor
        top_cf_paper = max(cf_map, key=lambda pid: cf_map[pid])
        nlp_hits = self._nlp_candidates(top_cf_paper, top_k=top_k * 3, exclude=seen)
        nlp_map: dict[str, float] = {h["paper_id"]: h["score"] for h in nlp_hits}

        # Union of CF candidates and NLP candidates, minus already-seen
        # Bug fix: operator precedence — (set(cf_map) | set(nlp_map)) - seen
        candidates: set[str] = (set(cf_map) | set(nlp_map)) - seen

        results: list[Recommendation] = []
        for pid in candidates:
            cf_s = cf_map.get(pid, 0.0)
            nlp_s = nlp_map.get(pid, 0.0)
            # Citation score uses the top CF paper as query anchor for consistency
            cite_s = self._citation_score(top_cf_paper, pid)

            # Full three-signal weighted fusion  ← gamma was missing before this fix
            fused = round(
                self.alpha * cf_s + self.beta * nlp_s + self.gamma * cite_s,
                4,
            )
            results.append(
                Recommendation(
                    paper_id=pid,
                    score=fused,
                    cf_score=round(cf_s, 4),
                    nlp_score=round(nlp_s, 4),
                    citation_score=round(cite_s, 4),
                )
            )

        return sorted(results, key=lambda r: r.score, reverse=True)[:top_k]