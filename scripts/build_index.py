"""
CLI: Generate SPECTER2 embeddings, build FAISS index, and build citation graph.

Three phases — all idempotent, all resumable:
  Phase 1 — Embed:    DB abstracts → SPECTER2 → embeddings.npy
  Phase 2 — Index:    embeddings.npy → FAISS IVFFlat → paper_index.faiss
  Phase 3 — Citations: citations table → co-citation map → citation_map.pkl

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --skip-embeddings   # resume after Phase 1
    python scripts/build_index.py --skip-citations    # skip graph build
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import typer
from loguru import logger
from rich.console import Console

from configs.settings import settings
from src.features.citation_graph import build_and_save as build_citation_graph
from src.features.embeddings import generate_embeddings, load_papers_from_db
from src.ingestion.db import SessionLocal
from src.models.faiss_index import build_index

app = typer.Typer(name="build-index", add_completion=False)
console = Console()


@app.command()
def main(
    checkpoint_every: int = typer.Option(
        1_000, "--checkpoint-every",
        help="Save partial embeddings every N papers (allows safe interrupt + resume).",
    ),
    skip_embeddings: bool = typer.Option(
        False, "--skip-embeddings",
        help="Skip Phase 1 — use existing embeddings.npy.",
    ),
    skip_citations: bool = typer.Option(
        False, "--skip-citations",
        help="Skip Phase 3 — do not build the citation graph.",
    ),
) -> None:
    """
    Build all ML artifacts needed before running train.py and the API.

    \b
    Phase 1 — Embeddings (resumable checkpoint every N papers)
    Phase 2 — FAISS nearest-neighbour index
    Phase 3 — Co-citation graph (γ branch of the hybrid scorer)
    """
    console.rule("[bold]Research Paper Recommender — Build Index[/bold]")

    emb_path = settings.data_dir / "embeddings.npy"
    ids_path = settings.data_dir / "paper_ids.npy"

    # ── Phase 1: Embeddings ───────────────────────────────────────────────────
    if skip_embeddings and emb_path.exists() and ids_path.exists():
        console.print(f"[yellow]Skipping Phase 1 — loading {emb_path.name}[/yellow]")
        embeddings = np.load(emb_path).astype("float32")
        paper_ids = np.load(ids_path, allow_pickle=True)
    else:
        console.print("\n[bold]Phase 1:[/bold] Generating SPECTER2 embeddings...")
        session = SessionLocal()
        try:
            paper_ids_list, texts = load_papers_from_db(session)
        finally:
            session.close()

        if not paper_ids_list:
            console.print("[red]No papers in database. Run ingest.py first.[/red]")
            raise typer.Exit(code=1)

        embeddings, paper_ids = generate_embeddings(
            texts=texts,
            paper_ids=paper_ids_list,
            checkpoint_every=checkpoint_every,
        )

    console.print(f"[green]✓ Embeddings:[/green] {embeddings.shape}")

    # ── Phase 2: FAISS index ──────────────────────────────────────────────────
    console.print("\n[bold]Phase 2:[/bold] Building FAISS index...")
    try:
        index = build_index(
            embeddings=embeddings,
            paper_ids=paper_ids,
            output_dir=settings.data_dir,
        )
        console.print(f"[green]✓ FAISS index:[/green] {index.index.ntotal:,} vectors")
    except Exception as exc:
        logger.exception(f"FAISS build failed: {exc}")
        raise typer.Exit(code=1)

    # ── Phase 3: Citation graph ───────────────────────────────────────────────
    if skip_citations:
        console.print("\n[yellow]Skipping Phase 3 — citation graph.[/yellow]")
    else:
        console.print("\n[bold]Phase 3:[/bold] Building co-citation graph...")
        try:
            citation_map = build_citation_graph(
                path=settings.data_dir / "citation_map.pkl"
            )
            console.print(
                f"[green]✓ Citation graph:[/green] {len(citation_map):,} nodes"
            )
        except Exception as exc:
            logger.warning(
                f"Citation graph build failed (non-fatal — γ=0 will be used): {exc}"
            )

    console.print("\n[bold green]All artifacts ready.[/bold green]")
    console.print("Next step: [bold]python scripts/train.py[/bold]  (or  make train)")


if __name__ == "__main__":
    app()