"""
Semantic Scholar ingestion client.

Design decisions:
- httpx (async-capable) over requests for future async support.
- tenacity for retry with exponential backoff on transient errors.
- Generator-based pagination so we never load the full result set in memory.
- Explicit field selection keeps payloads small and avoids hitting rate limits.
"""

from __future__ import annotations

import time
from typing import Any, Generator

import httpx
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from configs.settings import settings

# Fields we actually need — keep this list minimal to reduce payload size
PAPER_FIELDS = (
    "paperId,title,abstract,year,venue,citationCount,"
    "externalIds,fieldsOfStudy,references"
)


class SemanticScholarClient:
    """
    Thin, type-annotated wrapper around the Semantic Scholar Graph API v1.

    Public methods:
        fetch_paper(paper_id)         → single paper dict
        search_papers(query, limit)   → generator of paper dicts
        fetch_citations(paper_id)     → generator of cited paper dicts
    """

    def __init__(self) -> None:
        headers: dict[str, str] = {"Accept": "application/json"}
        if settings.semantic_scholar_api_key:
            headers["x-api-key"] = settings.semantic_scholar_api_key

        self._client = httpx.Client(
            base_url=settings.semantic_scholar_base_url,
            headers=headers,
            timeout=30.0,
        )

    # ── Core request with retry ───────────────────────────────────────────────

    @retry(
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> Any:
        """GET with retry + backoff. Raises on non-2xx."""
        response = self._client.get(endpoint, params=params)
        response.raise_for_status()
        time.sleep(settings.ingest_request_delay_s)  # polite rate limiting
        return response.json()

    # ── Public API ────────────────────────────────────────────────────────────

    def fetch_paper(self, paper_id: str) -> dict[str, Any] | None:
        """Fetch a single paper by Semantic Scholar ID."""
        try:
            return self._get(f"/paper/{paper_id}", params={"fields": PAPER_FIELDS})
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                logger.warning(f"Paper not found: {paper_id}")
                return None
            raise

    def search_papers(
        self,
        query: str,
        limit: int = 500,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Paginated paper search. Yields individual paper dicts.

        Args:
            query: Free-text search (e.g. "transformer language model").
            limit: Maximum total papers to yield.
        """
        offset = 0
        batch = settings.ingest_batch_size
        fetched = 0

        while fetched < limit:
            fetch_n = min(batch, limit - fetched)
            logger.debug(f"Fetching papers offset={offset} n={fetch_n}")

            data = self._get(
                "/paper/search",
                params={
                    "query": query,
                    "fields": PAPER_FIELDS,
                    "limit": fetch_n,
                    "offset": offset,
                },
            )

            papers: list[dict[str, Any]] = data.get("data", [])
            if not papers:
                break

            for paper in papers:
                yield paper
                fetched += 1

            offset += len(papers)

            # API signals no more results
            if data.get("next") is None:
                break

    def fetch_citations(
        self,
        paper_id: str,
        limit: int = 200,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Fetch papers that this paper cites (outbound references).
        Yields each cited paper dict.
        """
        offset = 0
        fetched = 0

        while fetched < limit:
            data = self._get(
                f"/paper/{paper_id}/references",
                params={
                    "fields": "paperId,title,abstract,year",
                    "limit": min(100, limit - fetched),
                    "offset": offset,
                },
            )

            refs: list[dict[str, Any]] = data.get("data", [])
            if not refs:
                break

            for ref in refs:
                cited = ref.get("citedPaper")
                if cited and cited.get("paperId"):
                    yield cited
                    fetched += 1

            offset += len(refs)
            if data.get("next") is None:
                break

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> SemanticScholarClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()