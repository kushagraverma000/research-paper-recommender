"""
CLI: Ingest papers from Semantic Scholar into PostgreSQL.

Usage:
    python scripts/ingest.py --query "transformer language model" --limit 5000
    python scripts/ingest.py --query "graph neural network" --limit 1000
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable when running scripts directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import typer
from loguru import logger
from rich.console import Console

from src.ingestion.pipeline import run_ingestion

app = typer.Typer(
    name="ingest",
    help="Fetch papers from Semantic Scholar and store in PostgreSQL.",
    add_completion=False,
)
console = Console()


@app.command()
def main(
    query: str = typer.Option(
        "machine learning",
        "--query", "-q",
        help="Search query sent to Semantic Scholar.",
    ),
    limit: int = typer.Option(
        5_000,
        "--limit", "-l",
        help="Maximum number of papers to ingest.",
        min=1,
        max=500_000,
    ),
) -> None:
    """
    Fetch up to LIMIT papers matching QUERY and persist them to the database.

    Also ingests each paper's outbound citation edges so the citation graph
    branch of the hybrid model has signal to work with.

    Example:
        python scripts/ingest.py --query "BERT NLP" --limit 2000
    """
    console.rule("[bold]Research Paper Recommender — Ingestion[/bold]")
    logger.info(f"Query='{query}'  limit={limit:,}")

    try:
        run_ingestion(query=query, limit=limit)
        console.print("\n[green]✓ Ingestion complete.[/green]")
        console.print("Next step: [bold]python scripts/build_index.py[/bold]")
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user. Progress has been committed.[/yellow]")
        raise typer.Exit(code=0)
    except Exception as exc:
        logger.exception(f"Ingestion failed: {exc}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()