# ─────────────────────────────────────────────────────────────────────────────
# Research Paper Recommender — Makefile
# Usage: make <target>
# ─────────────────────────────────────────────────────────────────────────────

.PHONY: help install install-dev lint format typecheck test test-unit \
        test-integration coverage ingest seed train build-index evaluate \
        serve docker-build docker-up docker-down clean

# Default target
help:
	@echo ""
	@echo "  Setup"
	@echo "    make install        Install package (prod deps)"
	@echo "    make install-dev    Install package + dev deps"
	@echo ""
	@echo "  Code quality"
	@echo "    make lint           Run ruff linter"
	@echo "    make format         Auto-format with ruff"
	@echo "    make typecheck      Run mypy"
	@echo ""
	@echo "  Tests"
	@echo "    make test           Run all tests with coverage"
	@echo "    make test-unit      Unit tests only (fast)"
	@echo "    make test-int       Integration tests only"
	@echo "    make coverage       Open HTML coverage report"
	@echo ""
	@echo "  Pipeline (run in order)"
	@echo "    make ingest         Fetch papers from Semantic Scholar"
	@echo "    make seed           Generate synthetic interactions (dev only)"
	@echo "    make build-index    Generate SPECTER2 embeddings + FAISS index"
	@echo "    make train          Train collaborative filtering model"
	@echo "    make evaluate       Run offline evaluation metrics"
	@echo ""
	@echo "  Serve"
	@echo "    make serve          Start FastAPI server locally"
	@echo "    make docker-build   Build Docker image"
	@echo "    make docker-up      Start full stack (API + Postgres)"
	@echo "    make docker-down    Stop and remove containers"
	@echo ""
	@echo "    make clean          Remove generated artifacts"
	@echo ""

# ── Setup ─────────────────────────────────────────────────────────────────────

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pre-commit install

# ── Code quality ──────────────────────────────────────────────────────────────

lint:
	ruff check src/ tests/ scripts/ configs/

format:
	ruff format src/ tests/ scripts/ configs/
	ruff check --fix src/ tests/ scripts/ configs/

typecheck:
	mypy src/

# ── Tests ─────────────────────────────────────────────────────────────────────

test:
	pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

test-unit:
	pytest tests/unit/ -v

test-int:
	pytest tests/integration/ -v

coverage:
	open htmlcov/index.html 2>/dev/null || xdg-open htmlcov/index.html

# ── Pipeline ──────────────────────────────────────────────────────────────────

QUERY   ?= "machine learning"
LIMIT   ?= 5000
EPOCHS  ?= 20

ingest:
	python scripts/ingest.py --query $(QUERY) --limit $(LIMIT)

seed:
	python scripts/seed_interactions.py --users 100 --interactions-per-user 20

build-index:
	python scripts/build_index.py

train:
	python scripts/train.py --epochs $(EPOCHS)

evaluate:
	python scripts/evaluate.py --k 5 --k 10 --k 20

# Full pipeline in one command (dev workflow)
pipeline: ingest seed build-index train evaluate

# ── Serve ─────────────────────────────────────────────────────────────────────

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -f docker/Dockerfile -t research-recommender:latest .

docker-up:
	docker compose -f docker/docker-compose.yml up --build

docker-down:
	docker compose -f docker/docker-compose.yml down -v

# ── Clean ─────────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml
	@echo "Cleaned. Run 'make clean-data' to also remove ML artifacts."

clean-data:
	rm -f data/processed/embeddings.npy
	rm -f data/processed/paper_ids.npy
	rm -f data/processed/paper_index.faiss
	rm -f data/processed/cf_model.pt
	@echo "ML artifacts removed. You will need to re-run the pipeline."