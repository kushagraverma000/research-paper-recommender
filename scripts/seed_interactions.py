"""
CLI: Seed synthetic user-paper interactions for development and demo.

Real deployments use real user behaviour. During development (before any
users exist), this script generates plausible interactions by:
  1. Creating N synthetic users.
  2. For each user, picking a random "interest cluster" of field tags.
  3. Simulating save/view/cite actions on papers matching that cluster.

This gives the CF model enough signal to train on and lets you demo
personalised recommendations end-to-end without real traffic.

Usage:
    python scripts/seed_interactions.py
    python scripts/seed_interactions.py --users 200 --interactions-per-user 30
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import typer
from loguru import logger
from rich.console import Console
from sqlalchemy import select

from src.ingestion.db import Paper, SessionLocal, User, UserInteraction, create_tables

app = typer.Typer(add_completion=False)
console = Console()

# Implicit feedback weights by action type
ACTION_RATINGS: dict[str, float] = {
    "view": 0.5,
    "save": 1.0,
    "cite": 2.0,
}

# Action sampling weights — views are common, cites are rare
ACTION_WEIGHTS = [0.6, 0.3, 0.1]


@app.command()
def main(
    users: int = typer.Option(100, "--users", "-u", help="Number of synthetic users to create."),
    interactions_per_user: int = typer.Option(
        20, "--interactions-per-user", "-i",
        help="Mean number of paper interactions per user.",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducibility."),
) -> None:
    """
    Generate synthetic user-paper interactions and write them to the database.

    Uses field-of-study clusters to make interactions realistic: each synthetic
    user consistently interacts with papers in 1-3 related fields.
    """
    random.seed(seed)
    create_tables()

    session = SessionLocal()
    try:
        papers = session.execute(select(Paper.id, Paper.fields_of_study)).all()
        if not papers:
            console.print("[red]No papers in database. Run ingest.py first.[/red]")
            raise typer.Exit(code=1)

        # Build field → paper mapping
        field_to_papers: dict[str, list[str]] = {}
        for paper_id, fields_json in papers:
            fields: list[str] = json.loads(fields_json) if fields_json else ["General"]
            for f in fields:
                field_to_papers.setdefault(f, []).append(paper_id)

        all_fields = list(field_to_papers)
        all_paper_ids = [p.id for p in papers]

        total_interactions = 0

        for user_idx in range(users):
            external_id = f"synthetic_user_{user_idx:04d}"

            # Upsert user
            user = session.execute(
                select(User).where(User.external_id == external_id)
            ).scalar_one_or_none()
            if not user:
                user = User(external_id=external_id)
                session.add(user)
                session.flush()  # get auto-incremented id

            # Each user has 1-3 interest fields
            interest_fields = random.sample(all_fields, k=min(random.randint(1, 3), len(all_fields)))
            candidate_ids = list({
                pid
                for f in interest_fields
                for pid in field_to_papers.get(f, [])
            })
            if not candidate_ids:
                candidate_ids = all_paper_ids

            n_interactions = max(1, int(random.gauss(interactions_per_user, interactions_per_user * 0.3)))
            chosen = random.sample(candidate_ids, k=min(n_interactions, len(candidate_ids)))

            for paper_id in chosen:
                action = random.choices(list(ACTION_RATINGS), weights=ACTION_WEIGHTS, k=1)[0]
                session.add(
                    UserInteraction(
                        user_id=user.id,
                        paper_id=paper_id,
                        action=action,
                        rating=ACTION_RATINGS[action],
                    )
                )
                total_interactions += 1

            if (user_idx + 1) % 10 == 0:
                session.commit()
                console.print(f"  Seeded {user_idx + 1}/{users} users...")

        session.commit()
        console.print(
            f"\n[green]✓ Seeded {users} users, "
            f"{total_interactions:,} interactions.[/green]"
        )
        console.print("Next step: [bold]python scripts/train.py[/bold]")

    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    app()