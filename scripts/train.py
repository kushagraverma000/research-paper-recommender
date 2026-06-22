"""
CLI: Train the Matrix Factorisation collaborative filtering model.

Reads user-paper interactions from PostgreSQL, trains a PyTorch MF model
with train/val split, early stopping, and checkpointing, then saves the
best model weights to disk.

Usage:
    python scripts/train.py
    python scripts/train.py --epochs 30 --embed-dim 128 --lr 0.0005
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import typer
from loguru import logger
from rich.console import Console

from configs.settings import settings
from src.models import cf_model as cf

app = typer.Typer(
    name="train",
    help="Train the collaborative filtering model.",
    add_completion=False,
)
console = Console()


@app.command()
def main(
    epochs: int = typer.Option(
        settings.cf_epochs,
        "--epochs", "-e",
        help="Number of training epochs (early stopping may halt sooner).",
    ),
    embed_dim: int = typer.Option(
        settings.cf_embedding_dim,
        "--embed-dim",
        help="User/paper embedding dimensionality.",
    ),
    lr: float = typer.Option(
        settings.cf_learning_rate,
        "--lr",
        help="Adam learning rate.",
    ),
    output: Path = typer.Option(
        settings.cf_model_path,
        "--output", "-o",
        help="Where to save the trained model checkpoint.",
    ),
) -> None:
    """
    Train the Matrix Factorisation model on all recorded user-paper interactions.

    The model uses implicit feedback (view=0.5, save=1.0, cite=2.0) and trains
    with MSE loss, saving the epoch with the lowest validation loss.

    Requires at least some interactions in the database — seed them with
    scripts/seed_interactions.py if starting from scratch.
    """
    console.rule("[bold]Research Paper Recommender — CF Training[/bold]")

    # Temporarily override settings for this run
    settings.cf_epochs = epochs
    settings.cf_embedding_dim = embed_dim
    settings.cf_learning_rate = lr

    try:
        model = cf.train(save_path=output)
        console.print(f"\n[green]✓ Model saved to {output}[/green]")
        console.print("Next step: [bold]python scripts/evaluate.py[/bold]")
    except ValueError as exc:
        console.print(f"[red]Training failed: {exc}[/red]")
        console.print(
            "Hint: make sure interactions exist in the DB. "
            "Run [bold]python scripts/seed_interactions.py[/bold] to generate synthetic ones."
        )
        raise typer.Exit(code=1)
    except Exception as exc:
        logger.exception(f"Unexpected training error: {exc}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()