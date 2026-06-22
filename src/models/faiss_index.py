"""
FAISS index: build, persist, load, and query.

Index choice:
- <10K papers  → IndexFlatIP  (exact, ~1ms per query)
- ≥10K papers  → IndexIVFFlat (approximate, <10ms at nprobe=64, ~95% recall)

ID mapping strategy:
- We do NOT use IndexIDMap — it wraps the inner index in a C++ object that
  causes memory issues when the underlying index is moved/copied.
- Instead: FAISS integer positions 0..N-1 map directly to paper_ids[i].
  The Python-side id_to_idx dict handles the reverse lookup.
- This is simpler, faster, and avoids all reconstruct() complications.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
from loguru import logger

from configs.settings import settings


class FaissIndex:
    """
    Thin wrapper around a flat FAISS index with Python-side ID mapping.

    Position i in the FAISS index corresponds to paper_ids[i].
    """

    def __init__(self, index: faiss.Index, paper_ids: np.ndarray) -> None:
        self.index = index
        self.paper_ids: np.ndarray = paper_ids.astype(object)
        self.id_to_idx: dict[str, int] = {
            str(pid): i for i, pid in enumerate(self.paper_ids.tolist())
        }
        # Keep a reference to the raw embeddings for get_vector()
        # (populated by build_index, None after load-from-disk)
        self._embeddings: np.ndarray | None = None

    # ── Query ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, float]]:
        """
        Find top-K most similar papers.

        Args:
            query_vector: Shape (D,), L2-normalised float32.
            top_k:        Number of results after exclusion.
            exclude_ids:  Paper IDs to skip.

        Returns:
            [{"paper_id": str, "score": float}, ...] sorted descending.
        """
        fetch_k = min(
            top_k + len(exclude_ids or set()) + 20,
            self.index.ntotal,
        )
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
        scores, indices = self.index.search(q, fetch_k)

        results: list[dict[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            pid = str(self.paper_ids[idx])
            if exclude_ids and pid in exclude_ids:
                continue
            results.append({"paper_id": pid, "score": float(score)})
            if len(results) == top_k:
                break
        return results

    def get_vector(self, paper_id: str) -> np.ndarray | None:
        """Return the stored embedding for a paper, or None if not found."""
        idx = self.id_to_idx.get(paper_id)
        if idx is None:
            return None
        # Use cached embeddings if available (after build_index)
        if self._embeddings is not None:
            return self._embeddings[idx].copy()
        # Fall back to FAISS reconstruct (works for FlatIP)
        vec = np.zeros(self.index.d, dtype="float32")
        try:
            self.index.reconstruct(idx, vec)
            return vec
        except Exception:
            return None

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, index_path: Path, ids_path: Path) -> None:
        faiss.write_index(self.index, str(index_path))
        np.save(str(ids_path), self.paper_ids)
        logger.success(f"FAISS index → {index_path} ({self.index.ntotal:,} vectors)")

    @classmethod
    def load(cls, index_path: Path, ids_path: Path) -> "FaissIndex":
        index = faiss.read_index(str(index_path))
        paper_ids = np.load(str(ids_path), allow_pickle=True)
        # Restore nprobe for IVF indices
        if isinstance(index, faiss.IndexIVF):
            index.nprobe = settings.faiss_n_probe
        logger.info(f"Loaded FAISS index: {index.ntotal:,} vectors d={index.d}")
        return cls(index=index, paper_ids=paper_ids)


# ── Builder ───────────────────────────────────────────────────────────────────

def build_index(
    embeddings: np.ndarray,
    paper_ids: np.ndarray,
    output_dir: Path | None = None,
) -> FaissIndex:
    """
    Build a FAISS index from a float32 embedding matrix and persist to disk.

    Args:
        embeddings: (N, D) float32, L2-normalised unit vectors.
        paper_ids:  (N,) str array, parallel to embeddings.
        output_dir: Directory for paper_index.faiss + paper_ids.npy.

    Returns:
        FaissIndex ready for queries.
    """
    output_dir = output_dir or settings.data_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    embeddings = np.ascontiguousarray(embeddings, dtype="float32")
    n, d = embeddings.shape
    logger.info(f"Building FAISS index: n={n:,} d={d}")

    if n < 10_000:
        logger.info("Using IndexFlatIP (exact)")
        index: faiss.Index = faiss.IndexFlatIP(d)
    else:
        n_clusters = min(settings.faiss_n_clusters, n // 10)
        logger.info(f"Using IndexIVFFlat n_clusters={n_clusters}")
        quantizer = faiss.IndexFlatIP(d)
        ivf = faiss.IndexIVFFlat(quantizer, d, n_clusters, faiss.METRIC_INNER_PRODUCT)
        ivf.train(embeddings)
        ivf.nprobe = settings.faiss_n_probe
        index = ivf

    # Add vectors — position i in the index = paper_ids[i]
    index.add(embeddings)

    faiss_obj = FaissIndex(index=index, paper_ids=paper_ids)
    # Cache embeddings so get_vector() works without reconstruct()
    faiss_obj._embeddings = embeddings.copy()
    faiss_obj.save(
        index_path=output_dir / "paper_index.faiss",
        ids_path=output_dir / "paper_ids.npy",
    )
    return faiss_obj