"""
Citation graph feature builder.

Builds a co-citation neighbour map from the citations table in PostgreSQL.
This map is the input to the γ·citation_score branch of the hybrid scorer.

Co-citation definition:
    Papers A and B are co-citation neighbours if they are both cited by
    the same third paper C.  This is different from direct citation —
    it captures "papers that appear together in reference lists", which
    is a strong signal of topical relatedness even when abstract language
    differs.

Output:
    citation_map: dict[paper_id, set[paper_id]]
    → For each paper, the set of papers that share at least one
      common citing paper.

The map is saved as a pickle file for fast reloading at API startup.
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

from loguru import logger
from sqlalchemy import select
from sqlalchemy.orm import Session

from configs.settings import settings
from src.ingestion.db import Citation, SessionLocal


CitationMap = dict[str, set[str]]


def build_citation_map(session: Session) -> CitationMap:
    """
    Build a co-citation neighbour map from the citations table.

    Algorithm (O(E) time, O(N²) worst-case space but sparse in practice):
      1. Group citation edges by citing_paper_id → list of cited papers.
      2. For every pair (A, B) in the same citing paper's reference list,
         add each to the other's neighbour set.

    Args:
        session: Active SQLAlchemy session.

    Returns:
        co_cite_map: paper_id → set of co-cited paper_ids.
    """
    logger.info("Loading citation edges from database...")
    rows = session.execute(
        select(Citation.citing_paper_id, Citation.cited_paper_id)
    ).all()

    if not rows:
        logger.warning("No citations found in database. Citation graph will be empty.")
        return {}

    # Step 1: Group cited papers by their citing paper
    citing_to_cited: dict[str, list[str]] = defaultdict(list)
    for citing_id, cited_id in rows:
        citing_to_cited[citing_id].append(cited_id)

    logger.info(
        f"Loaded {len(rows):,} citation edges across "
        f"{len(citing_to_cited):,} citing papers."
    )

    # Step 2: Build co-citation pairs
    co_cite_map: dict[str, set[str]] = defaultdict(set)
    pair_count = 0

    for citing_id, cited_list in citing_to_cited.items():
        # Only generate pairs within groups — avoid O(N²) on highly-cited papers
        if len(cited_list) > 200:
            cited_list = cited_list[:200]  # cap to keep memory bounded

        for i, paper_a in enumerate(cited_list):
            for paper_b in cited_list[i + 1 :]:
                co_cite_map[paper_a].add(paper_b)
                co_cite_map[paper_b].add(paper_a)
                pair_count += 1

    logger.success(
        f"Citation graph built: {len(co_cite_map):,} nodes, "
        f"{pair_count:,} co-citation pairs."
    )
    return dict(co_cite_map)


def save_citation_map(
    citation_map: CitationMap,
    path: Path | None = None,
) -> Path:
    """Persist citation map to disk as a pickle file."""
    path = path or (settings.data_dir / "citation_map.pkl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(citation_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.success(f"Citation map saved → {path}")
    return path


def load_citation_map(path: Path | None = None) -> CitationMap:
    """
    Load citation map from disk.

    Returns an empty dict if the file doesn't exist (citation branch disabled).
    """
    path = path or (settings.data_dir / "citation_map.pkl")
    if not path.exists():
        logger.warning(
            f"Citation map not found at {path}. "
            "Citation scoring disabled. Run build_index.py to generate it."
        )
        return {}
    with open(path, "rb") as f:
        citation_map: CitationMap = pickle.load(f)
    logger.info(f"Loaded citation map: {len(citation_map):,} nodes from {path}")
    return citation_map


def build_and_save(path: Path | None = None) -> CitationMap:
    """Convenience entry point for scripts/build_index.py."""
    session: Session = SessionLocal()
    try:
        citation_map = build_citation_map(session)
    finally:
        session.close()
    if citation_map:
        save_citation_map(citation_map, path)
    return citation_map