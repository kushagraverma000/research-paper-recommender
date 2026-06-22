"""
Pydantic v2 request/response schemas.

Explicit schemas (rather than returning raw dicts) give:
- Auto-generated OpenAPI documentation.
- Input validation at the boundary.
- mypy coverage on response shapes.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from configs.settings import settings


# ── Request params ────────────────────────────────────────────────────────────

class PaperRecommendParams(BaseModel):
    paper_id: str = Field(..., description="Semantic Scholar paper ID", min_length=1)
    top_k: int = Field(
        default=settings.default_top_k,
        ge=1,
        le=settings.max_top_k,
        description="Number of recommendations to return.",
    )
    exclude_ids: list[str] = Field(
        default_factory=list,
        description="Paper IDs to exclude from results.",
    )


class UserRecommendParams(BaseModel):
    user_id: int = Field(..., description="Internal user ID", gt=0)
    top_k: int = Field(
        default=settings.default_top_k,
        ge=1,
        le=settings.max_top_k,
    )
    seen_paper_ids: list[str] = Field(
        default_factory=list,
        description="Papers the user has already seen — will be excluded.",
    )


# ── Response schemas ──────────────────────────────────────────────────────────

class RecommendationItem(BaseModel):
    paper_id: str
    score: float = Field(description="Fused recommendation score ∈ [0, 1]")
    cf_score: float = Field(description="Collaborative filtering component")
    nlp_score: float = Field(description="NLP embedding similarity component")
    citation_score: float = Field(description="Citation graph component")


class RecommendationResponse(BaseModel):
    query_paper_id: str | None = None
    query_user_id: int | None = None
    top_k: int
    recommendations: list[RecommendationItem]


class HealthResponse(BaseModel):
    status: str                  # "ok" | "degraded"
    model_loaded: bool
    n_papers_indexed: int
    version: str = "0.1.0"