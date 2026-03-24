from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_ingest_and_stats() -> None:
    text = "Machine learning systems require good data quality and clear observability. " * 10
    ingest_response = client.post("/ingest", json={"doc_id": "doc-1", "content": text})
    assert ingest_response.status_code == 200
    assert ingest_response.json()["chunks_added"] >= 1

    stats_response = client.get("/stats")
    assert stats_response.status_code == 200
    assert stats_response.json()["documents"] >= 1


def test_ask_returns_results() -> None:
    query_response = client.post("/ask", json={"query": "data quality", "top_k": 2})
    assert query_response.status_code == 200
    assert "results" in query_response.json()
