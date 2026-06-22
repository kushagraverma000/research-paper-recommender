"""
CLI: Evaluate the hybrid recommender offline and print a metrics table.

Uses leave-one-out evaluation:
  - For each user with ≥2 interactions, hold out their most recent paper.
  - Ask the recommender for top-K results.
  - Check whether the held-out paper appears in the results.

Prints Precision@K, Recall@K, NDCG@K, and Hit Rate@K for K ∈ {5, 10, 20}.
Also compares CF-only vs full hybrid so you can show the improvement.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --k 5 10 20 --sample 500
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table
from sqlalchemy import select
from sqlalchemy.orm import Session

from configs.settings import settings
from src.evaluation.metrics import MetricResults, evaluate_multi_k
from src.ingestion.db import SessionLocal, UserInteraction
from src.models.hybrid_scorer import HybridScorer

app = typer.Typer(add_completion=False)
console = Console()


def _load_user_histories(session: Session, min_interactions: int = 2) -> dict[int, list[str]]:
    """Return {user_id: [paper_id, ...]} sorted by interaction time (oldest first)."""
    rows = session.execute(
        select(
            UserInteraction.user_id,
            UserInteraction.paper_id,
            UserInteraction.created_at,
        ).order_by(UserInteraction.user_id, UserInteraction.created_at)
    ).all()

    histories: dict[int, list[str]] = {}
    for row in rows:
        histories.setdefault(row.user_id, []).append(row.paper_id)

    return {uid: pids for uid, pids in histories.items() if len(pids) >= min_interactions}


def _build_metrics_table(results_by_name: dict[str, list[MetricResults]]) -> Table:
    table = Table(title="Offline Evaluation Results", show_header=True, header_style="bold")
    table.add_column("Model", style="bold", min_width=16)
    table.add_column("K", justify="center")
    table.add_column("Precision@K", justify="right")
    table.add_column("Recall@K", justify="right")
    table.add_column("NDCG@K", justify="right")
    table.add_column("Hit Rate@K", justify="right")
    table.add_column("N queries", justify="right")

    for model_name, results in results_by_name.items():
        for r in results:
            table.add_row(
                model_name,
                str(r.k),
                f"{r.precision:.4f}",
                f"{r.recall:.4f}",
                f"{r.ndcg:.4f}",
                f"{r.hit_rate:.4f}",
                str(r.n_queries),
            )
        table.add_section()

    return table


@app.command()
def main(
    k_values: list[int] = typer.Option(
        [5, 10, 20],
        "--k",
        help="Cut-off ranks to evaluate at.",
    ),
    sample: int = typer.Option(
        500,
        "--sample",
        help="Evaluate on at most this many users (random sample for speed).",
    ),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """
    Run leave-one-out offline evaluation across all users with ≥2 interactions.

    Compares:
      • NLP-only  (SPECTER2 embedding similarity, no user history)
      • CF-only   (matrix factorisation, no NLP)
      • Hybrid    (weighted fusion of both)

    The comparison table is the key result to include in your README/portfolio.
    """
    console.rule("[bold]Research Paper Recommender — Evaluation[/bold]")
    random.seed(seed)

    # ── Load artifacts ────────────────────────────────────────────────────────
    console.print("Loading model artifacts...")
    try:
        scorer = HybridScorer.from_disk()
    except FileNotFoundError as exc:
        console.print(f"[red]Missing artifact: {exc}[/red]")
        console.print("Run build_index.py and train.py first.")
        raise typer.Exit(code=1)

    # ── Load interaction histories ────────────────────────────────────────────
    session = SessionLocal()
    try:
        histories = _load_user_histories(session)
    finally:
        session.close()

    if not histories:
        console.print("[red]No user interactions found.[/red]")
        raise typer.Exit(code=1)

    user_ids = list(histories)
    if len(user_ids) > sample:
        user_ids = random.sample(user_ids, sample)

    console.print(f"Evaluating on {len(user_ids)} users...")

    # ── Leave-one-out split ───────────────────────────────────────────────────
    # Hold out the LAST paper each user interacted with as ground truth.
    predictions_hybrid: list[list[str]] = []
    predictions_nlp: list[list[str]] = []
    predictions_cf: list[list[str]] = []
    ground_truth: list[set[str]] = []

    max_k = max(k_values)

    for uid in user_ids:
        history = histories[uid]
        held_out = history[-1]
        seen = set(history[:-1])

        gt = {held_out}

        # Hybrid (full model)
        hybrid_recs = scorer.recommend_for_user(uid, top_k=max_k, seen_paper_ids=seen)
        predictions_hybrid.append([r.paper_id for r in hybrid_recs])

        # NLP-only — anchor on user's most recently seen paper
        if history[:-1]:
            nlp_recs = scorer.recommend_for_paper(history[-2], top_k=max_k, exclude_ids=seen)
            predictions_nlp.append([r.paper_id for r in nlp_recs])
        else:
            predictions_nlp.append([])

        # CF-only — zero out NLP weight temporarily
        original_beta = scorer.beta
        original_alpha = scorer.alpha
        scorer.alpha = 1.0
        scorer.beta = 0.0
        scorer.gamma = 0.0
        cf_recs = scorer.recommend_for_user(uid, top_k=max_k, seen_paper_ids=seen)
        predictions_cf.append([r.paper_id for r in cf_recs])
        scorer.alpha = original_alpha
        scorer.beta = original_beta
        scorer.gamma = settings.fusion_gamma

        ground_truth.append(gt)

    # ── Compute metrics ───────────────────────────────────────────────────────
    results_by_name = {
        "NLP only": evaluate_multi_k(predictions_nlp, ground_truth, k_values),
        "CF only": evaluate_multi_k(predictions_cf, ground_truth, k_values),
        "Hybrid (full)": evaluate_multi_k(predictions_hybrid, ground_truth, k_values),
    }

    console.print()
    console.print(_build_metrics_table(results_by_name))
    console.print(
        "\n[dim]Tip: copy this table into your README to show measurable improvement.[/dim]"
    )


if __name__ == "__main__":
    app()