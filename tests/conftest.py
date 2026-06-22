"""
pytest configuration.

Adds the project root to sys.path so that `src.*` and `configs.*`
are importable in all tests without installing the package first.
Also defines shared fixtures used across unit and integration tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Insert project root so `import src.X` works from any test file
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch

from src.models.cf_model import MatrixFactorisation


# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def tiny_embeddings() -> np.ndarray:
    """16-dim L2-normalised float32 embeddings for 100 fake papers."""
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((100, 16)).astype("float32")
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / norms


@pytest.fixture(scope="session")
def tiny_paper_ids() -> np.ndarray:
    """Parallel paper ID array for tiny_embeddings."""
    return np.array([f"paper_{i:04d}" for i in range(100)], dtype=object)


@pytest.fixture(scope="session")
def small_cf_model() -> MatrixFactorisation:
    """Tiny trained-looking CF model (10 users, 50 papers, dim=8)."""
    model = MatrixFactorisation(n_users=10, n_papers=50, embed_dim=8)
    model.eval()
    return model