"""
Matrix Factorisation model for collaborative filtering.

Architecture: standard MF with learned user and item embeddings.
Loss: Mean Squared Error on observed (user, paper, rating) triples.

Design decisions:
- Separate user/paper biases improve accuracy on skewed interaction distributions.
- DataLoader handles shuffling and mini-batching; no manual loop indexing.
- Checkpoint saves best validation loss, not last epoch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from torch.utils.data import DataLoader, Dataset, random_split

from configs.settings import settings
from src.ingestion.db import SessionLocal, UserInteraction


# ── Dataset ───────────────────────────────────────────────────────────────────

@dataclass
class InteractionBatch:
    user_idx: torch.Tensor   # (B,)
    paper_idx: torch.Tensor  # (B,)
    rating: torch.Tensor     # (B,)


class InteractionDataset(Dataset[InteractionBatch]):
    """
    Sparse user–paper interaction matrix as a flat PyTorch dataset.
    Integer-encodes user IDs and paper IDs for embedding lookup.
    """

    def __init__(
        self,
        user_indices: np.ndarray,
        paper_indices: np.ndarray,
        ratings: np.ndarray,
    ) -> None:
        self.user_idx = torch.tensor(user_indices, dtype=torch.long)
        self.paper_idx = torch.tensor(paper_indices, dtype=torch.long)
        self.rating = torch.tensor(ratings, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.rating)

    def __getitem__(self, idx: int) -> InteractionBatch:
        return InteractionBatch(
            user_idx=self.user_idx[idx],
            paper_idx=self.paper_idx[idx],
            rating=self.rating[idx],
        )


def interaction_collate_fn(batch: list[InteractionBatch]) -> InteractionBatch:
    """
    Custom collate function to safely stack custom InteractionBatch objects
    into grouped mini-batches.
    """
    return InteractionBatch(
        user_idx=torch.stack([item.user_idx for item in batch]),
        paper_idx=torch.stack([item.paper_idx for item in batch]),
        rating=torch.stack([item.rating for item in batch]),
    )


# ── Model ─────────────────────────────────────────────────────────────────────

class MatrixFactorisation(nn.Module):
    """
    UV^T decomposition with biases.

    Predicted rating: dot(u_embed, p_embed) + user_bias + paper_bias + global_bias
    """

    def __init__(self, n_users: int, n_papers: int, embed_dim: int) -> None:
        super().__init__()
        self.user_embed = nn.Embedding(n_users, embed_dim)
        self.paper_embed = nn.Embedding(n_papers, embed_dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.paper_bias = nn.Embedding(n_papers, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        nn.init.normal_(self.user_embed.weight, std=0.01)
        nn.init.normal_(self.paper_embed.weight, std=0.01)

    def forward(
        self,
        user_idx: torch.Tensor,
        paper_idx: torch.Tensor,
    ) -> torch.Tensor:
        u = self.user_embed(user_idx)      # (B, D)
        p = self.paper_embed(paper_idx)    # (B, D)
        dot = (u * p).sum(dim=1)           # (B,)
        bias = (
            self.user_bias(user_idx).squeeze(1)
            + self.paper_bias(paper_idx).squeeze(1)
            + self.global_bias
        )
        return dot + bias                  # (B,)

    def paper_scores(
        self,
        user_idx: torch.Tensor,
        all_paper_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Vectorised score for one user against all papers.
        Returns shape (n_papers,).
        """
        u = self.user_embed(user_idx.unsqueeze(0))    # (1, D)
        p = self.paper_embed(all_paper_idx)            # (P, D)
        return (u * p).sum(dim=1) + self.paper_bias(all_paper_idx).squeeze(1)


# ── Training ──────────────────────────────────────────────────────────────────

def load_interactions(
    session: Session,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    """
    Pull all interactions from DB and integer-encode user/paper IDs.

    Returns:
        user_indices, paper_indices, ratings, user_id_map, paper_id_map
    """
    rows = session.execute(
        select(
            UserInteraction.user_id,
            UserInteraction.paper_id,
            UserInteraction.rating,
        )
    ).all()

    if not rows:
        raise ValueError("No interactions found. Run ingestion first.")

    user_ids = sorted({r.user_id for r in rows})
    paper_ids = sorted({r.paper_id for r in rows})
    user_map = {uid: i for i, uid in enumerate(user_ids)}
    paper_map = {pid: i for i, pid in enumerate(paper_ids)}

    u_idx = np.array([user_map[r.user_id] for r in rows], dtype=np.int64)
    p_idx = np.array([paper_map[r.paper_id] for r in rows], dtype=np.int64)
    rats = np.array([r.rating for r in rows], dtype=np.float32)

    logger.info(
        f"Interactions: {len(rows)} rows, "
        f"{len(user_ids)} users, {len(paper_ids)} papers"
    )
    return u_idx, p_idx, rats, user_map, paper_map


def train(save_path: Path | None = None) -> MatrixFactorisation:
    """
    Full training loop with train/val split, early stopping, checkpointing.

    Returns the best model (lowest validation loss).
    """
    save_path = save_path or settings.cf_model_path
    save_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on {device}")

    session: Session = SessionLocal()
    try:
        u_idx, p_idx, rats, user_map, paper_map = load_interactions(session)
    finally:
        session.close()

    n_users = len(user_map)
    n_papers = len(paper_map)
    dataset = InteractionDataset(u_idx, p_idx, rats)

    val_size = int(len(dataset) * settings.test_split_ratio)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds,
        batch_size=settings.cf_batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=interaction_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=settings.cf_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=interaction_collate_fn,
    )

    model = MatrixFactorisation(n_users, n_papers, settings.cf_embedding_dim).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings.cf_learning_rate,
        weight_decay=settings.cf_weight_decay,
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience, patience_counter = 5, 0

    for epoch in range(1, settings.cf_epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            u = batch.user_idx.to(device)
            p = batch.paper_idx.to(device)
            r = batch.rating.to(device)
            preds = model(u, p)
            loss = criterion(preds, r)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(r)
        train_loss /= train_size

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                u = batch.user_idx.to(device)
                p = batch.paper_idx.to(device)
                r = batch.rating.to(device)
                val_loss += criterion(model(u, p), r).item() * len(r)
        val_loss /= val_size

        logger.info(
            f"Epoch {epoch:03d}/{settings.cf_epochs} | "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}"
        )

        # ── Checkpoint best model ─────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "n_users": n_users,
                    "n_papers": n_papers,
                    "embed_dim": settings.cf_embedding_dim,
                    "user_map": user_map,
                    "paper_map": paper_map,
                },
                save_path,
            )
            logger.success(f"New best val_loss={best_val_loss:.4f} → saved.")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}.")
                break

    logger.info(f"Training done. Best val_loss={best_val_loss:.4f}")
    return model


def load_model(path: Path | None = None) -> tuple[MatrixFactorisation, dict, dict]:
    """
    Load a saved CF model from disk.

    Returns:
        model, user_id_map, paper_id_map
    """
    path = path or settings.cf_model_path
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = MatrixFactorisation(
        n_users=checkpoint["n_users"],
        n_papers=checkpoint["n_papers"],
        embed_dim=checkpoint["embed_dim"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["user_map"], checkpoint["paper_map"]