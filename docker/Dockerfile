# ── Stage 1: builder ──────────────────────────────────────────────────────────
# Install dependencies in an isolated layer so they are cached independently
# from source code changes.
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps needed to compile some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -e ".[dev]"


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
# Lean image — only what's needed to run the API.
FROM python:3.11-slim AS runtime

WORKDIR /app

# Runtime system deps only (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source
COPY configs/ ./configs/
COPY src/     ./src/

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/data/processed && \
    chown -R appuser:appuser /app

USER appuser

# ML artifacts (embeddings + FAISS index + CF model) are mounted at runtime.
# During local dev: docker compose mounts ./data/processed → /app/data/processed
# In production (ECS): mount an EFS volume or pre-bake into the image.
VOLUME ["/app/data/processed"]

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"

CMD ["uvicorn", "src.api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]