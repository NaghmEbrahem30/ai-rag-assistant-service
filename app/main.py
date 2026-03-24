from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.rag_engine import RAGEngine

app = FastAPI(title="AI RAG Assistant Service")
engine = RAGEngine()


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=2, max_length=100)
    content: str = Field(min_length=20)


class AskRequest(BaseModel):
    query: str = Field(min_length=3, max_length=300)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "ai-rag-assistant-service", "status": "ok"}


@app.post("/ingest")
def ingest(payload: IngestRequest) -> dict[str, int | str]:
    chunk_count = engine.ingest(payload.doc_id, payload.content)
    return {"doc_id": payload.doc_id, "chunks_added": chunk_count}


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, list[dict[str, str | float]]]:
    results = engine.ask(payload.query, payload.top_k)
    return {"results": results}


@app.get("/stats")
def stats() -> dict[str, int]:
    return engine.stats()
