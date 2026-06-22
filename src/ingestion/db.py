"""
Database layer: SQLAlchemy 2.0 ORM models + session factory.

Design decisions:
- DeclarativeBase (not the legacy Base = declarative_base()) for type safety.
- Mapped[T] annotations make column types explicit and mypy-checkable.
- Separate session factory keeps DB setup out of model definitions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Generator

from loguru import logger
from sqlalchemy import (
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from configs.settings import settings


# ── Base ──────────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ── Models ────────────────────────────────────────────────────────────────────

class Paper(Base):
    """Canonical paper record sourced from Semantic Scholar / ArXiv."""

    __tablename__ = "papers"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # S2 paper ID
    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str | None] = mapped_column(Text)
    year: Mapped[int | None] = mapped_column()
    venue: Mapped[str | None] = mapped_column(String(256))
    citation_count: Mapped[int] = mapped_column(default=0)
    arxiv_id: Mapped[str | None] = mapped_column(String(32), index=True)
    fields_of_study: Mapped[str | None] = mapped_column(Text)  # JSON array string
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    interactions: Mapped[list[UserInteraction]] = relationship(
        back_populates="paper", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"Paper(id={self.id!r}, title={self.title[:40]!r})"


class User(Base):
    """Represents a researcher / end-user of the system."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    external_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    interactions: Mapped[list[UserInteraction]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"User(id={self.id}, external_id={self.external_id!r})"


class UserInteraction(Base):
    """
    Sparse user–paper interaction matrix row.

    Implicit feedback: rating is derived from action type.
      view  → 0.5  (weak signal)
      save  → 1.0  (strong signal)
      cite  → 2.0  (strongest signal — they cited it in their own work)
    """

    __tablename__ = "user_interactions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id"), nullable=False)
    action: Mapped[str] = mapped_column(String(16))   # view | save | cite
    rating: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    user: Mapped[User] = relationship(back_populates="interactions")
    paper: Mapped[Paper] = relationship(back_populates="interactions")

    __table_args__ = (
        Index("ix_user_paper", "user_id", "paper_id"),
    )


class Citation(Base):
    """
    Directed citation edge: citing_paper_id → cited_paper_id.
    Powers the citation graph branch of the hybrid model.
    """

    __tablename__ = "citations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    citing_paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id"))
    cited_paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id"))

    __table_args__ = (
        Index("ix_citation_pair", "citing_paper_id", "cited_paper_id", unique=True),
    )


# ── Engine + session factory ──────────────────────────────────────────────────

_engine = create_engine(
    settings.database_url,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,          # detect stale connections
    echo=False,
)

SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)


def create_tables() -> None:
    """Create all tables (idempotent — safe to call on every startup)."""
    logger.info("Creating database tables if not present...")
    Base.metadata.create_all(_engine)
    logger.info("Database ready.")


def get_session() -> Generator[Session, None, None]:
    """
    FastAPI dependency that yields a DB session and guarantees cleanup.

    Usage:
        @app.get("/")
        def route(db: Session = Depends(get_session)):
            ...
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()