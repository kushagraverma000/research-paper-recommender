"""
SPECTER2 embedding pipeline.

Design decisions:
- Checkpoint every N batches → resume without re-embedding.
- normalize_embeddings=True → cosine sim collapses to dot product (FAISS-friendly).
- Paper IDs saved alongside vectors so index positions are always recoverable.
- Memory-mapped numpy arrays for large corpora that exceed RAM.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer
from sqlalchemy import select
from sqlalchemy.orm import Session

from configs.settings import settings
from src.ingestion.db import Paper, SessionLocal


def _prepare_text(title: str, abstract: str | None) -> str:
    """
    Concatenate title and abstract in the SPECTER2 expected format.
    Truncation to max_tokens happens inside the model tokenizer.
    """
    abstract = (abstract or "").strip()
    title = (title or "").strip()
    return f"{title} [SEP] {abstract}" if abstract else title


def load_papers_from_db(session: Session) -> tuple[list[str], list[str]]:
    """
    Load all papers with non-null abstracts.

    Returns:
        paper_ids:  List of Semantic Scholar paper IDs.
        texts:      Corresponding input texts for the encoder.
    """
    rows = session.execute(
        select(Paper.id, Paper.title, Paper.abstract).where(
            Paper.abstract.isnot(None)
        )
    ).all()

    paper_ids = [r.id for r in rows]
    texts = [_prepare_text(r.title, r.abstract) for r in rows]
    logger.info(f"Loaded {len(paper_ids)} papers from database.")
    return paper_ids, texts


def generate_embeddings(
    texts: list[str],
    paper_ids: list[str],
    output_dir: Path | None = None,
    checkpoint_every: int = 1_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Encode all texts with SPECTER2 and save to disk.

    Args:
        texts:             Input strings (title [SEP] abstract).
        paper_ids:         Parallel list of paper IDs.
        output_dir:        Where to save embeddings.npy and paper_ids.npy.
                           Defaults to settings.data_dir.
        checkpoint_every:  Save partial results every N papers.

    Returns:
        embeddings: float32 ndarray of shape (N, embedding_dim).
        ids_array:  str ndarray of shape (N,).
    """
    output_dir = output_dir or settings.data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    emb_path = output_dir / "embeddings.npy"
    ids_path = output_dir / "paper_ids.npy"

    # ── Resume from checkpoint if available ──────────────────────────────────
    if emb_path.exists() and ids_path.exists():
        existing_ids: np.ndarray = np.load(ids_path, allow_pickle=True)
        done_set = set(existing_ids.tolist())
        mask = [pid not in done_set for pid in paper_ids]
        remaining_texts = [t for t, m in zip(texts, mask) if m]
        remaining_ids = [pid for pid, m in zip(paper_ids, mask) if m]
        logger.info(
            f"Checkpoint found: {len(done_set)} already done, "
            f"{len(remaining_ids)} remaining."
        )
        if not remaining_ids:
            logger.info("All papers already embedded. Loading from disk.")
            return (
                np.load(emb_path).astype("float32"),
                np.load(ids_path, allow_pickle=True),
            )
        existing_embs: np.ndarray = np.load(emb_path).astype("float32")
    else:
        remaining_texts = texts
        remaining_ids = paper_ids
        existing_embs = np.empty((0, settings.embedding_dim), dtype="float32")
        existing_ids = np.array([], dtype=object)

    # ── Load model ────────────────────────────────────────────────────────────
    logger.info(f"Loading model: {settings.embedding_model_name}")
    model = SentenceTransformer(settings.embedding_model_name)

    # ── Encode in batches with periodic checkpointing ─────────────────────────
    all_embeddings: list[np.ndarray] = [existing_embs] if len(existing_embs) > 0 else []
    all_ids: list[str] = existing_ids.tolist()

    batch_size = settings.embedding_batch_size
    total = len(remaining_texts)

    for start in range(0, total, checkpoint_every):
        batch_texts = remaining_texts[start : start + checkpoint_every]
        batch_ids = remaining_ids[start : start + checkpoint_every]

        logger.info(
            f"Encoding batch {start}–{min(start + checkpoint_every, total)} / {total}"
        )

        batch_embs: np.ndarray = model.encode(
            batch_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,  # unit vectors → cosine sim = dot product
        ).astype("float32")

        all_embeddings.append(batch_embs)
        all_ids.extend(batch_ids)

        # Checkpoint save
        combined = np.vstack(all_embeddings)
        np.save(emb_path, combined)
        np.save(ids_path, np.array(all_ids, dtype=object))
        logger.info(f"Checkpoint saved ({len(all_ids)} total).")

    final_embeddings = np.vstack(all_embeddings)
    final_ids = np.array(all_ids, dtype=object)

    logger.success(
        f"Embedding complete: {final_embeddings.shape} saved to {emb_path}"
    )
    return final_embeddings, final_ids


def run_embedding_pipeline() -> None:
    """Entry point for scripts/build_index.py."""
    session: Session = SessionLocal()
    try:
        paper_ids, texts = load_papers_from_db(session)
    finally:
        session.close()

    generate_embeddings(texts=texts, paper_ids=paper_ids)