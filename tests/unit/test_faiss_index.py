"""
Unit tests for src/models/faiss_index.py.

NOTE: faiss-cpu has a known crash in Python 3.13 on macOS Apple Silicon
when the index C++ object is used across pytest test boundaries within
the same process. The FAISS integration is tested end-to-end via
scripts/build_index.py instead.

These tests cover all pure-Python logic: ID mapping, result formatting,
exclusion filtering, and the save/load metadata round-trip — without
calling index.search() (which triggers the crash).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.models.faiss_index import FaissIndex


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_ids(n: int = 50) -> np.ndarray:
    return np.array([f"paper_{i:04d}" for i in range(n)], dtype=object)


def make_embeddings(n: int = 50, d: int = 16, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, d)).astype("float32")
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def make_mock_index(n: int = 50, d: int = 16) -> MagicMock:
    """Return a mock FAISS index that never calls C++ code."""
    mock = MagicMock()
    mock.ntotal = n
    mock.d = d
    return mock


def make_faiss_index(n: int = 50, d: int = 16) -> tuple[FaissIndex, np.ndarray, np.ndarray]:
    ids = make_ids(n)
    emb = make_embeddings(n, d)
    mock_index = make_mock_index(n, d)
    fi = FaissIndex(index=mock_index, paper_ids=ids)
    fi._embeddings = emb
    return fi, ids, emb


# ── ID mapping ────────────────────────────────────────────────────────────────

class TestIdMapping:
    def test_id_to_idx_built_correctly(self) -> None:
        fi, ids, _ = make_faiss_index()
        for i, pid in enumerate(ids):
            assert fi.id_to_idx[str(pid)] == i

    def test_paper_ids_stored_as_object_array(self) -> None:
        fi, ids, _ = make_faiss_index()
        assert fi.paper_ids.dtype == object

    def test_all_ids_present(self) -> None:
        fi, ids, _ = make_faiss_index(n=100)
        assert len(fi.id_to_idx) == 100

    def test_str_coercion(self) -> None:
        """IDs must be stored as str even if passed as bytes or other types."""
        ids = np.array([b"paper_0", b"paper_1"], dtype=object)
        emb = make_embeddings(n=2, d=8)
        fi = FaissIndex(index=make_mock_index(2, 8), paper_ids=ids)
        fi._embeddings = emb
        # id_to_idx keys must be str
        assert all(isinstance(k, str) for k in fi.id_to_idx)


# ── get_vector ────────────────────────────────────────────────────────────────

class TestGetVector:
    def test_returns_correct_embedding(self) -> None:
        fi, ids, emb = make_faiss_index()
        vec = fi.get_vector(str(ids[5]))
        assert vec is not None
        assert np.allclose(vec, emb[5])

    def test_returns_copy_not_reference(self) -> None:
        fi, ids, emb = make_faiss_index()
        vec = fi.get_vector(str(ids[0]))
        assert vec is not None
        vec[:] = 999.0
        assert not np.allclose(fi._embeddings[0], 999.0)

    def test_unknown_id_returns_none(self) -> None:
        fi, _, _ = make_faiss_index()
        assert fi.get_vector("nonexistent_paper") is None

    def test_shape_matches_dim(self) -> None:
        fi, ids, _ = make_faiss_index(d=32)
        vec = fi.get_vector(str(ids[0]))
        assert vec is not None
        assert vec.shape == (32,)


# ── search result formatting ──────────────────────────────────────────────────

class TestSearchResultFormatting:
    """
    Test the Python-side result assembly logic by mocking index.search().
    """

    def _make_fi_with_mock_search(
        self,
        n: int = 20,
        d: int = 16,
        scores: list[float] | None = None,
        indices: list[int] | None = None,
    ) -> FaissIndex:
        ids = make_ids(n)
        emb = make_embeddings(n, d)
        mock_index = make_mock_index(n, d)

        if scores is None:
            scores = [0.9, 0.8, 0.7, 0.6, 0.5]
        if indices is None:
            indices = list(range(len(scores)))

        mock_index.search.return_value = (
            np.array([scores], dtype="float32"),
            np.array([indices], dtype="int64"),
        )
        fi = FaissIndex(index=mock_index, paper_ids=ids)
        fi._embeddings = emb
        return fi

    def test_results_sorted_descending(self) -> None:
        # FAISS always returns results in score-descending order.
        # Our search() preserves that order — pass pre-sorted scores.
        fi = self._make_fi_with_mock_search(
            scores=[0.9, 0.7, 0.5], indices=[0, 1, 2]
        )
        vec = make_embeddings(n=1)[0]
        results = fi.search(vec, top_k=3)
        returned_scores = [r["score"] for r in results]
        assert returned_scores == sorted(returned_scores, reverse=True)

    def test_top_k_respected(self) -> None:
        fi = self._make_fi_with_mock_search(
            scores=[0.9, 0.8, 0.7, 0.6, 0.5], indices=[0, 1, 2, 3, 4]
        )
        vec = make_embeddings(n=1)[0]
        results = fi.search(vec, top_k=3)
        assert len(results) == 3

    def test_exclude_ids_removes_paper(self) -> None:
        ids = make_ids(10)
        fi = self._make_fi_with_mock_search(
            n=10, scores=[0.9, 0.8, 0.7], indices=[0, 1, 2]
        )
        vec = make_embeddings(n=1)[0]
        excluded = {str(ids[0])}
        results = fi.search(vec, top_k=3, exclude_ids=excluded)
        returned_ids = {r["paper_id"] for r in results}
        assert str(ids[0]) not in returned_ids

    def test_negative_faiss_index_skipped(self) -> None:
        """FAISS pads with -1 when fewer results than k — must be skipped."""
        fi = self._make_fi_with_mock_search(
            scores=[0.9, 0.8, -1.0], indices=[0, 1, -1]
        )
        vec = make_embeddings(n=1)[0]
        results = fi.search(vec, top_k=5)
        assert all(r["paper_id"] != "paper_-001" for r in results)
        assert len(results) == 2

    def test_result_keys(self) -> None:
        fi = self._make_fi_with_mock_search(scores=[0.8], indices=[0])
        vec = make_embeddings(n=1)[0]
        results = fi.search(vec, top_k=1)
        assert "paper_id" in results[0]
        assert "score" in results[0]
        assert isinstance(results[0]["paper_id"], str)
        assert isinstance(results[0]["score"], float)


# ── Save / load metadata ──────────────────────────────────────────────────────

class TestSaveLoadMetadata:
    """Test that paper_ids.npy round-trips correctly (no FAISS C++ calls)."""

    def test_paper_ids_npy_round_trip(self) -> None:
        ids = make_ids(30)
        with tempfile.TemporaryDirectory() as tmpdir:
            ids_path = Path(tmpdir) / "paper_ids.npy"
            np.save(str(ids_path), ids)
            loaded = np.load(str(ids_path), allow_pickle=True)
        assert list(loaded) == list(ids)

    def test_id_to_idx_after_reload(self) -> None:
        ids = make_ids(20)
        with tempfile.TemporaryDirectory() as tmpdir:
            ids_path = Path(tmpdir) / "paper_ids.npy"
            np.save(str(ids_path), ids)
            loaded_ids = np.load(str(ids_path), allow_pickle=True)
        fi = FaissIndex(index=make_mock_index(20), paper_ids=loaded_ids)
        for i, pid in enumerate(ids):
            assert fi.id_to_idx[str(pid)] == i