"""
Integration tests for the FastAPI application.

These tests start the full app (using TestClient / AsyncClient) with a
mock HybridScorer so they run without any ML artifacts on disk.
Tests cover: health endpoint, recommend endpoints, error handling,
input validation, and 503 behaviour before model is loaded.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.models.hybrid_scorer import Recommendation


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_mock_scorer(
    paper_recs: list[Recommendation] | None = None,
    user_recs: list[Recommendation] | None = None,
) -> MagicMock:
    """Build a mock HybridScorer with controllable return values."""
    scorer = MagicMock()
    scorer.faiss_index.index.ntotal = 42_000

    default_recs = [
        Recommendation(
            paper_id=f"paper_{i}",
            score=round(0.9 - i * 0.05, 2),
            cf_score=round(0.8 - i * 0.05, 2),
            nlp_score=round(0.7 - i * 0.05, 2),
            citation_score=0.0,
        )
        for i in range(10)
    ]

    scorer.recommend_for_paper.return_value = paper_recs or default_recs
    scorer.recommend_for_user.return_value = user_recs or default_recs
    return scorer


@pytest.fixture()
def ready_client() -> TestClient:
    """App with model loaded and ready."""
    app = create_app()
    scorer = _make_mock_scorer()
    app.state.scorer = scorer
    app.state.ready = True
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def unready_client() -> TestClient:
    """App before model has loaded."""
    app = create_app()
    app.state.ready = False
    app.state.scorer = None
    return TestClient(app, raise_server_exceptions=False)


# ── Health endpoint ───────────────────────────────────────────────────────────

class TestHealth:
    def test_returns_200_when_ready(self, ready_client: TestClient) -> None:
        r = ready_client.get("/health")
        assert r.status_code == 200

    def test_health_payload(self, ready_client: TestClient) -> None:
        body = ready_client.get("/health").json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["n_papers_indexed"] == 42_000
        assert "version" in body

    def test_degraded_when_unready(self, unready_client: TestClient) -> None:
        body = unready_client.get("/health").json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False


# ── /recommend/paper ──────────────────────────────────────────────────────────

class TestRecommendByPaper:
    def test_happy_path(self, ready_client: TestClient) -> None:
        r = ready_client.get("/recommend/paper", params={"paper_id": "abc123"})
        assert r.status_code == 200

    def test_response_shape(self, ready_client: TestClient) -> None:
        body = ready_client.get(
            "/recommend/paper", params={"paper_id": "abc123", "top_k": 5}
        ).json()
        assert body["query_paper_id"] == "abc123"
        assert body["top_k"] == 5
        assert isinstance(body["recommendations"], list)
        rec = body["recommendations"][0]
        assert "paper_id" in rec
        assert "score" in rec
        assert "cf_score" in rec
        assert "nlp_score" in rec

    def test_scorer_called_with_correct_args(self, ready_client: TestClient) -> None:
        ready_client.get("/recommend/paper", params={"paper_id": "xyz", "top_k": 7})
        scorer = ready_client.app.state.scorer
        scorer.recommend_for_paper.assert_called_once()
        call_kwargs = scorer.recommend_for_paper.call_args.kwargs
        assert call_kwargs["paper_id"] == "xyz"
        assert call_kwargs["top_k"] == 7

    def test_404_when_no_results(self, ready_client: TestClient) -> None:
        ready_client.app.state.scorer.recommend_for_paper.return_value = []
        r = ready_client.get("/recommend/paper", params={"paper_id": "unknown"})
        assert r.status_code == 404
        assert "No recommendations" in r.json()["detail"]

    def test_503_when_not_ready(self, unready_client: TestClient) -> None:
        r = unready_client.get("/recommend/paper", params={"paper_id": "abc"})
        assert r.status_code == 503

    def test_top_k_validation_too_large(self, ready_client: TestClient) -> None:
        r = ready_client.get("/recommend/paper", params={"paper_id": "abc", "top_k": 9999})
        assert r.status_code == 422  # Pydantic validation error

    def test_top_k_validation_zero(self, ready_client: TestClient) -> None:
        r = ready_client.get("/recommend/paper", params={"paper_id": "abc", "top_k": 0})
        assert r.status_code == 422

    def test_missing_paper_id_returns_422(self, ready_client: TestClient) -> None:
        r = ready_client.get("/recommend/paper")
        assert r.status_code == 422


# ── /recommend/user ───────────────────────────────────────────────────────────

class TestRecommendForUser:
    def test_happy_path(self, ready_client: TestClient) -> None:
        r = ready_client.get("/recommend/user", params={"user_id": 1})
        assert r.status_code == 200

    def test_response_shape(self, ready_client: TestClient) -> None:
        body = ready_client.get(
            "/recommend/user", params={"user_id": 42, "top_k": 3}
        ).json()
        assert body["query_user_id"] == 42
        assert body["top_k"] == 3
        assert len(body["recommendations"]) <= 3

    def test_404_cold_start_user(self, ready_client: TestClient) -> None:
        ready_client.app.state.scorer.recommend_for_user.return_value = []
        r = ready_client.get("/recommend/user", params={"user_id": 9999})
        assert r.status_code == 404

    def test_invalid_user_id_string(self, ready_client: TestClient) -> None:
        r = ready_client.get("/recommend/user", params={"user_id": "not_an_int"})
        assert r.status_code == 422

    def test_user_id_zero_invalid(self, ready_client: TestClient) -> None:
        r = ready_client.get("/recommend/user", params={"user_id": 0})
        assert r.status_code == 422

    def test_scores_are_sorted_descending(self, ready_client: TestClient) -> None:
        body = ready_client.get("/recommend/user", params={"user_id": 1}).json()
        scores = [r["score"] for r in body["recommendations"]]
        assert scores == sorted(scores, reverse=True)


# ── OpenAPI schema ────────────────────────────────────────────────────────────

class TestOpenAPISchema:
    def test_docs_endpoint_available(self, ready_client: TestClient) -> None:
        r = ready_client.get("/docs")
        assert r.status_code == 200

    def test_openapi_json_valid(self, ready_client: TestClient) -> None:
        r = ready_client.get("/openapi.json")
        assert r.status_code == 200
        schema = r.json()
        assert "paths" in schema
        assert "/recommend/paper" in schema["paths"]
        assert "/recommend/user" in schema["paths"]
        assert "/health" in schema["paths"]