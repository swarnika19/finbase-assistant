from fastapi.testclient import TestClient
from app.ingest import load_chunks
from app.main import app

client = TestClient(app)

def test_all_documents_loaded():
    assert {c["source"] for c in load_chunks()} == {f"sample_{i}.pdf" for i in range(1, 7)}

def test_answer_has_citation():
    d = client.post("/api/chat", json={"question": "What is the minimum FD deposit?"}).json()
    assert d["grounded"] and d["sources"][0]["document"] == "sample_1.pdf"

def test_unrelated_question_refused():
    assert not client.post("/api/chat", json={"question": "Weather in Paris tomorrow?"}).json()["grounded"]

def test_empty_rejected():
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
