"""
Central settings — loaded once at startup, injected everywhere.
All values can be overridden via environment variables or a .env file.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Paths ─────────────────────────────────────────────────────────────────
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = Field(default=None)  # resolved in validator
    embeddings_path: Path = Field(default=None)
    faiss_index_path: Path = Field(default=None)
    cf_model_path: Path = Field(default=None)

    @field_validator("data_dir", mode="before")
    @classmethod
    def resolve_data_dir(cls, v: Path | None, info: object) -> Path:
        base = Path(__file__).resolve().parent.parent
        return v or base / "data" / "processed"

    @field_validator("embeddings_path", mode="before")
    @classmethod
    def resolve_embeddings(cls, v: Path | None, info: object) -> Path:
        base = Path(__file__).resolve().parent.parent
        return v or base / "data" / "processed" / "embeddings.npy"

    @field_validator("faiss_index_path", mode="before")
    @classmethod
    def resolve_faiss(cls, v: Path | None, info: object) -> Path:
        base = Path(__file__).resolve().parent.parent
        return v or base / "data" / "processed" / "paper_index.faiss"

    @field_validator("cf_model_path", mode="before")
    @classmethod
    def resolve_cf_model(cls, v: Path | None, info: object) -> Path:
        base = Path(__file__).resolve().parent.parent
        return v or base / "data" / "processed" / "cf_model.pt"

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = Field(
        default="postgresql://postgres:password@localhost:5432/recommender",
        description="PostgreSQL connection string",
    )

    # ── Semantic Scholar ──────────────────────────────────────────────────────
    semantic_scholar_api_key: str = Field(default="", description="S2 API key")
    semantic_scholar_base_url: str = "https://api.semanticscholar.org/graph/v1"
    ingest_batch_size: int = 100
    ingest_request_delay_s: float = 1.0  # stay under rate limits

    # ── Embedding model ───────────────────────────────────────────────────────
    embedding_model_name: str = "allenai/specter2_base"
    embedding_dim: int = 768
    embedding_batch_size: int = 64
    max_tokens: int = 512

    # ── FAISS index ───────────────────────────────────────────────────────────
    faiss_n_clusters: int = 1024
    faiss_n_probe: int = 64           # recall vs latency tradeoff

    # ── Collaborative filtering ───────────────────────────────────────────────
    cf_embedding_dim: int = 64
    cf_learning_rate: float = 1e-3
    cf_weight_decay: float = 1e-5
    cf_epochs: int = 20
    cf_batch_size: int = 512

    # ── Hybrid fusion weights (α·CF + β·NLP + γ·Citation) ───────────────────
    fusion_alpha: float = 0.5         # CF weight
    fusion_beta: float = 0.35         # NLP embedding weight
    fusion_gamma: float = 0.15        # Citation graph weight

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    default_top_k: int = 10
    max_top_k: int = 50

    # ── Evaluation ────────────────────────────────────────────────────────────
    eval_k_values: list[int] = [5, 10, 20]
    test_split_ratio: float = 0.2


# Singleton — import this everywhere
settings = Settings()