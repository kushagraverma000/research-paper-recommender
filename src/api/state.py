"""
Typed application state attached to FastAPI's app.state.

Using a typed dataclass instead of raw attribute assignment gives
mypy coverage and makes the shape of shared state explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.models.hybrid_scorer import HybridScorer


@dataclass
class AppState:
    scorer: HybridScorer | None = field(default=None)
    ready: bool = field(default=False)
