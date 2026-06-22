"""Health check router."""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """
    Liveness + readiness probe.
    Returns 200 when the model is loaded and ready to serve.
    AWS ECS / Kubernetes health checks hit this endpoint.
    """
    ready: bool = getattr(request.app.state, "ready", False)
    scorer = getattr(request.app.state, "scorer", None)
    n_papers = scorer.faiss_index.index.ntotal if scorer else 0

    return HealthResponse(
        status="ok" if ready else "degraded",
        model_loaded=ready,
        n_papers_indexed=n_papers,
    )