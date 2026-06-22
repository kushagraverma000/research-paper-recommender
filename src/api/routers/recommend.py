"""
Recommendation endpoints.

GET /recommend/paper  — paper-to-paper (item-based CF + NLP)
GET /recommend/user   — user-personalised (full hybrid)
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from src.api.schemas import (
    PaperRecommendParams,
    RecommendationItem,
    RecommendationResponse,
    UserRecommendParams,
)
from src.models.hybrid_scorer import HybridScorer, Recommendation

router = APIRouter()


def get_scorer(request: Request) -> HybridScorer:
    """FastAPI dependency: extract scorer from app state."""
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not yet loaded. Retry in a few seconds.",
        )
    return request.app.state.scorer  # type: ignore[no-any-return]


def _to_items(recs: list[Recommendation]) -> list[RecommendationItem]:
    return [
        RecommendationItem(
            paper_id=r.paper_id,
            score=r.score,
            cf_score=r.cf_score,
            nlp_score=r.nlp_score,
            citation_score=r.citation_score,
        )
        for r in recs
    ]


@router.get("/paper", response_model=RecommendationResponse)
async def recommend_by_paper(
    paper_id: str,
    top_k: int = 10,
    scorer: HybridScorer = Depends(get_scorer),
) -> RecommendationResponse:
    """
    Paper-to-paper recommendations.
    Cold-start safe: works even for new users with no history.

    Args:
        paper_id: Semantic Scholar paper ID to use as the query.
        top_k:    Number of similar papers to return (max 50).
    """
    params = PaperRecommendParams(paper_id=paper_id, top_k=top_k)
    recs = scorer.recommend_for_paper(
        paper_id=params.paper_id,
        top_k=params.top_k,
        exclude_ids=set(params.exclude_ids),
    )
    if not recs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No recommendations found for paper_id={paper_id!r}. "
                   "Ensure the paper is in the index.",
        )
    return RecommendationResponse(
        query_paper_id=paper_id,
        top_k=params.top_k,
        recommendations=_to_items(recs),
    )


@router.get("/user", response_model=RecommendationResponse)
async def recommend_for_user(
    user_id: int,
    top_k: int = 10,
    scorer: HybridScorer = Depends(get_scorer),
) -> RecommendationResponse:
    """
    Personalised recommendations for a known user.
    Requires the user to have ≥1 interaction in the database.

    Args:
        user_id: Internal integer user ID.
        top_k:   Number of recommendations to return.
    """
    params = UserRecommendParams(user_id=user_id, top_k=top_k)
    recs = scorer.recommend_for_user(
        user_id=params.user_id,
        top_k=params.top_k,
        seen_paper_ids=set(params.seen_paper_ids),
    )
    if not recs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No recommendations for user_id={user_id}. "
                   "User may be new (cold start) or not found.",
        )
    return RecommendationResponse(
        query_user_id=user_id,
        top_k=params.top_k,
        recommendations=_to_items(recs),
    )