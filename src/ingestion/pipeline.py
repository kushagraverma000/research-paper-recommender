"""
Ingestion pipeline: fetch papers from Semantic Scholar → persist to PostgreSQL.

Responsibilities:
- Upsert papers (idempotent re-runs).
- Store citation edges.
- Log progress via rich progress bar.
"""

from __future__ import annotations

import json

from loguru import logger
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src.ingestion.db import Citation, Paper, SessionLocal, create_tables
from src.ingestion.semantic_scholar import SemanticScholarClient


def _paper_row(raw: dict) -> dict:
    """Map raw S2 API response to Paper table columns."""
    external_ids: dict = raw.get("externalIds") or {}
    fields = raw.get("fieldsOfStudy") or []
    return {
        "id": raw["paperId"],
        "title": (raw.get("title") or "")[:2000],
        "abstract": raw.get("abstract"),
        "year": raw.get("year"),
        "venue": (raw.get("venue") or "")[:256] or None,
        "citation_count": raw.get("citationCount") or 0,
        "arxiv_id": external_ids.get("ArXiv"),
        "fields_of_study": json.dumps(fields) if fields else None,
    }


def _upsert_papers(session: Session, rows: list[dict]) -> None:
    """
    Upsert a batch of paper rows.
    Uses PostgreSQL's ON CONFLICT DO UPDATE so re-runs are safe.
    """
    if not rows:
        return
    stmt = (
        insert(Paper)
        .values(rows)
        .on_conflict_do_update(
            index_elements=["id"],
            set_={
                "citation_count": insert(Paper).excluded.citation_count,
                "abstract": insert(Paper).excluded.abstract,
            },
        )
    )
    session.execute(stmt)


def _upsert_citations(
    session: Session,
    citing_id: str,
    cited_ids: list[str],
) -> None:
    if not cited_ids:
        return
    rows = [
        {"citing_paper_id": citing_id, "cited_paper_id": cid}
        for cid in cited_ids
    ]
    stmt = (
        insert(Citation)
        .values(rows)
        .on_conflict_do_nothing(index_elements=["citing_paper_id", "cited_paper_id"])
    )
    session.execute(stmt)


def run_ingestion(query: str = "machine learning", limit: int = 5_000) -> None:
    """
    Full ingestion run:
      1. Create tables if missing.
      2. Search S2 for `limit` papers matching `query`.
      3. For each paper, also ingest its outbound citations.
      4. Commit in batches of 100.

    Args:
        query: Search term sent to Semantic Scholar.
        limit: Total papers to ingest (citations are additional).
    """
    create_tables()

    client = SemanticScholarClient()
    session: Session = SessionLocal()

    paper_buffer: list[dict] = []
    citation_buffer: list[tuple[str, list[str]]] = []
    commit_every = 100

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task("Ingesting papers...", total=limit)

        try:
            for raw in client.search_papers(query=query, limit=limit):
                if not raw.get("paperId"):
                    continue

                paper_buffer.append(_paper_row(raw))

                # Collect citation edges
                cited_ids = [
                    ref["citedPaper"]["paperId"]
                    for ref in (raw.get("references") or [])
                    if ref.get("citedPaper") and ref["citedPaper"].get("paperId")
                ]
                if cited_ids:
                    citation_buffer.append((raw["paperId"], cited_ids))

                # Flush buffer
                if len(paper_buffer) >= commit_every:
                    _upsert_papers(session, paper_buffer)
                    for citing_id, cited_ids in citation_buffer:
                        _upsert_citations(session, citing_id, cited_ids)
                    session.commit()
                    progress.advance(task, len(paper_buffer))
                    paper_buffer.clear()
                    citation_buffer.clear()

            # Final flush
            if paper_buffer:
                _upsert_papers(session, paper_buffer)
                for citing_id, cited_ids in citation_buffer:
                    _upsert_citations(session, citing_id, cited_ids)
                session.commit()
                progress.advance(task, len(paper_buffer))

        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
            client.close()

    logger.info(f"Ingestion complete. Fetched up to {limit} papers.")