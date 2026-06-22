<div align="center">

# 📚 Research Paper Recommender System

### Production-Grade Hybrid Recommendation Engine for Academic Literature Discovery

A scalable recommendation system that combines **Collaborative Filtering**, **Scientific NLP Embeddings**, and **Citation Graph Learning** to deliver personalized and context-aware research paper recommendations.

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?logo=fastapi)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-blue?logo=postgresql)](https://www.postgresql.org/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange)](https://github.com/facebookresearch/faiss)

[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker)](https://www.docker.com/)
[![AWS ECS](https://img.shields.io/badge/AWS-ECS%20Fargate-FF9900?logo=amazonaws)](https://aws.amazon.com/ecs/)
[![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?logo=githubactions)](https://github.com/features/actions)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Type Checked](https://img.shields.io/badge/Type%20Checked-MyPy-blue)](https://mypy-lang.org/)
[![Tests](https://img.shields.io/badge/Tested-PyTest-success)](https://pytest.org/)

</div>

---

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-features">Features</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-project-structure">Project Structure</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-api-reference">API</a>
</p>

---

## 🚀 Overview

Research Paper Recommender System is a production-grade hybrid recommendation engine designed to help researchers discover highly relevant academic literature.

Traditional recommendation systems often struggle with:

* Cold-start papers with little interaction history
* Sparse user engagement data
* Limited semantic understanding of research content
* Ignoring citation relationships between papers

This project addresses these challenges by combining:

* **Collaborative Filtering** for personalization
* **Scientific Document Embeddings** for semantic understanding
* **Citation Graph Learning** for structural knowledge discovery
* **FAISS Vector Search** for scalable retrieval

The result is a modern recommendation pipeline capable of generating personalized, content-aware recommendations while maintaining low-latency inference suitable for production deployment.

---

## 🏗️ Architecture

```text
                        ┌─────────────────────┐
                        │ Semantic Scholar API│
                        └──────────┬──────────┘
                                   │
                        ┌──────────▼──────────┐
                        │      ArXiv API      │
                        └──────────┬──────────┘
                                   │
                                   ▼
                    ┌─────────────────────────┐
                    │ Data Ingestion Pipeline │
                    └──────────┬──────────────┘
                               │
                               ▼
                    ┌─────────────────────────┐
                    │      PostgreSQL         │
                    └──────────┬──────────────┘
                               │
           ┌───────────────────┼───────────────────┐
           ▼                   ▼                   ▼

 Collaborative       Scientific NLP       Citation Graph
   Filtering          Embeddings             Features
  (PyTorch MF)         (SPECTER2)           (Node2Vec)

           └───────────────────┼───────────────────┘
                               ▼
                     Hybrid Ranking Engine
                               │
                               ▼
                        FAISS ANN Index
                               │
                               ▼
                         FastAPI Service
                               │
                               ▼
                      Docker + AWS ECS
```

---

## ✨ Features

### Recommendation Engine

* Hybrid Recommendation Architecture
* Personalized User Recommendations
* Scientific Paper Similarity Search
* Citation-Aware Ranking
* Cold-Start Mitigation Strategy
* Weighted Multi-Signal Scoring

### Machine Learning

* Matrix Factorization using PyTorch
* Scientific NLP Embeddings with SPECTER2
* Citation Graph Embeddings using Node2Vec
* Feature Engineering Pipeline
* Offline Evaluation Framework

### Backend Engineering

* FastAPI REST API
* Async Database Operations
* Type-Safe Pydantic Models
* Modular Service Architecture
* Structured Configuration Management

### MLOps & Infrastructure

* Dockerized Deployment
* AWS ECS Ready
* GitHub Actions CI/CD
* Automated Testing
* Static Type Checking
* Code Quality Enforcement
* Reproducible Training Pipelines

---

## 🔍 Core Components

### Data Ingestion

Academic metadata is collected and normalized from multiple sources.

**Sources**

* ArXiv
* Semantic Scholar
* User Interaction Events

**Capabilities**

* Asynchronous ingestion
* Incremental updates
* Data validation
* PostgreSQL persistence

---

### Scientific Document Understanding

Research papers are converted into dense semantic representations using domain-specific language models.

**Models**

* SPECTER2
* SciBERT

These embeddings capture:

* Research topics
* Semantic similarity
* Methodological relationships
* Domain relevance

---

### Collaborative Filtering

Learns user preferences from historical interaction patterns.

**Implemented Using**

* Matrix Factorization
* PyTorch

**Benefits**

* Personalized recommendations
* User preference modeling
* Behavioral learning

---

### Citation Graph Learning

Research papers naturally form citation networks.

Node2Vec embeddings capture:

* Research communities
* Structural similarity
* Influential papers
* Citation neighborhoods

---

### Hybrid Ranking Engine

Final recommendations are generated using a weighted fusion of:

* Collaborative Filtering Scores
* Semantic Similarity Scores
* Citation Graph Scores

This enables stronger recommendation quality while reducing common recommender-system limitations.

---

### Vector Retrieval

Semantic retrieval is powered by:

* FAISS Approximate Nearest Neighbor Search

Benefits include:

* Low-latency retrieval
* Scalable vector search
* Efficient similarity matching
* Production-ready indexing

---

## 🛠️ Tech Stack

| Layer            | Technologies           |
| ---------------- | ---------------------- |
| Machine Learning | PyTorch, Scikit-Learn  |
| Scientific NLP   | SPECTER2, SciBERT      |
| Graph Learning   | Node2Vec               |
| Vector Search    | FAISS                  |
| Data Processing  | Pandas, NumPy          |
| Database         | PostgreSQL             |
| ORM              | SQLAlchemy             |
| Backend          | FastAPI, Pydantic      |
| Serving          | Uvicorn                |
| Infrastructure   | Docker, AWS ECS        |
| CI/CD            | GitHub Actions         |
| Testing          | PyTest                 |
| Code Quality     | Ruff, MyPy, Pre-Commit |

---

## 📂 Project Structure

```text
research-recommender/
│
├── .github/
│   └── workflows/
│
├── configs/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docker/
│
├── notebooks/
│
├── scripts/
│   ├── ingest.py
│   ├── build_index.py
│   ├── train.py
│   └── evaluate.py
│
├── src/
│   ├── api/
│   ├── ingestion/
│   ├── features/
│   ├── models/
│   └── evaluation/
│
└── tests/
```

---

## 🚀 Quickstart

### Prerequisites

* Python 3.10+
* PostgreSQL
* Docker (optional)

---

### Clone Repository

```bash
git clone https://github.com/yourusername/research-recommender.git

cd research-recommender
```

---

### Install Dependencies

```bash
pip install -e ".[dev]"
```

---

### Configure Environment

```bash
cp configs/env.example .env
```

Update the environment variables:

```env
DATABASE_URL=
SEMANTIC_SCHOLAR_API_KEY=
```

---

## ⚙️ Running the Pipeline

### Step 1 — Ingest Research Papers

```bash
python scripts/ingest.py --limit 10000
```

### Step 2 — Generate Embeddings & Build FAISS Index

```bash
python scripts/build_index.py
```

### Step 3 — Train Recommendation Models

```bash
python scripts/train.py
```

### Step 4 — Evaluate Models

```bash
python scripts/evaluate.py
```

### Step 5 — Launch API Service

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🐳 Docker Deployment

Launch the entire stack locally:

```bash
docker compose up --build
```

Services include:

* FastAPI
* PostgreSQL
* FAISS Retrieval Layer

---

## 🔌 API Reference

Interactive Swagger Documentation:

```text
http://localhost:8000/docs
```

---

### Get Recommendations

```http
GET /recommend
```

Parameters:

```text
paper_id
top_k
```

Returns hybrid recommendations based on a seed paper.

---

### Personalized Recommendations

```http
GET /recommend/user
```

Parameters:

```text
user_id
top_k
```

Returns recommendations using user interaction history.

---

### Similar Papers

```http
GET /similar
```

Parameters:

```text
paper_id
top_k
```

Returns semantically similar papers using vector search.

---

### Health Check

```http
GET /health
```

Used for readiness and liveness monitoring.

---

## 🎯 Engineering Highlights

* Designed a hybrid recommendation architecture combining collaborative, semantic, and graph-based signals.
* Built scalable semantic retrieval using FAISS Approximate Nearest Neighbor Search.
* Developed asynchronous ingestion pipelines for academic metadata collection.
* Implemented a modular ML pipeline for training, evaluation, and serving.
* Applied software engineering best practices including testing, static typing, linting, and CI/CD.
* Containerized deployment workflows for cloud-native environments.

---

## 🔮 Future Improvements

* Learning-to-Rank Models
* Online Recommendation Feedback Loops
* Real-Time User Event Streaming
* Distributed Vector Databases
* Kubernetes Deployment
* MLflow Experiment Tracking
* Feature Store Integration
* A/B Testing Framework

---

## 🧪 Testing

Run the full test suite:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 🔍 Code Quality

Linting:

```bash
ruff check . --fix
```

Type Checking:

```bash
mypy src/
```

---

## 📄 License

This project is licensed under the MIT License.

See the `LICENSE` file for more information.
