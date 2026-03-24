# AI RAG Assistant Service

Production-style Retrieval-Augmented Generation (RAG) API built with FastAPI and vector retrieval.

## Why this project is strong

- Demonstrates AI system design beyond a simple chatbot
- Uses retrieval pipeline with chunk indexing and semantic search
- Includes API tests, Docker setup, and CI automation
- Structured for scaling to external vector DB and LLM providers

## Features

- `POST /ingest` to ingest knowledge documents
- `POST /ask` to retrieve top relevant context for a query
- `GET /stats` to inspect indexed documents and chunks

## Architecture

- `app/main.py` - API endpoints and orchestration
- `app/rag_engine.py` - chunking, vectorization, retrieval logic
- `tests/` - API behavior tests
- `.github/workflows/ci.yml` - CI pipeline

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Docker

```bash
docker compose up --build
```

## Test

```bash
pytest -q
```
