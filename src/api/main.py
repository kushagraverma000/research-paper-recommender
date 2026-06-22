"""
FastAPI application entry point.

Design decisions:
- Lifespan context manager loads all heavy artifacts once at startup.
- Citation map loaded from disk if available; scorer degrades gracefully without it.
- Router separation keeps concerns clean: health vs recommend.
- Global exception handler converts unexpected errors to structured JSON.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger

from src.api.routers import health, recommend
from src.features.citation_graph import load_citation_map
from src.models.hybrid_scorer import HybridScorer


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Load ML artifacts once at startup, release on shutdown.

    Loads in order:
      1. Citation graph (optional — scorer works without it, γ=0)
      2. HybridScorer (CF model + FAISS index + citation map)
    """
    logger.info("Starting up — loading ML artifacts...")
    try:
        citation_map = load_citation_map()   # returns {} gracefully if missing
        scorer = HybridScorer.from_disk(citation_map=citation_map)
        app.state.scorer = scorer
        app.state.ready = True
        logger.success(
            f"Ready | {scorer.faiss_index.index.ntotal:,} papers indexed | "
            f"citation_map={len(citation_map):,} nodes"
        )
    except FileNotFoundError as exc:
        logger.error(
            f"Missing ML artifact: {exc}. "
            "Run build_index.py and train.py before starting the API."
        )
        app.state.scorer = None
        app.state.ready = False
    except Exception as exc:
        logger.exception(f"Startup failed: {exc}")
        app.state.scorer = None
        app.state.ready = False

    yield  # ← application serves requests here

    logger.info("Shutting down.")
    app.state.ready = False


def create_app() -> FastAPI:
    app = FastAPI(
        title="Research Paper Recommender",
        description=(
            "Hybrid recommendation engine: collaborative filtering "
            "+ SPECTER2 NLP embeddings + citation graph fusion.\n\n"
            "Run `/health` to check readiness before querying."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.include_router(health.router, tags=["Health"])
    app.include_router(recommend.router, prefix="/recommend", tags=["Recommend"])

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(f"Unhandled error on {request.method} {request.url}: {exc}")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check server logs."},
        )

    return app


app = create_app()