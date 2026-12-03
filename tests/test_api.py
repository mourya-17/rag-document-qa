import pytest
from fastapi.testclient import TestClient

from backend import config, llm, retrieval
from backend.main import app

REAL_CHAT = llm._chat  # captured before any test stubs it


@pytest.fixture
def client():
    return TestClient(app)


def upload(client, path):
    with open(path, "rb") as f:
        return client.post("/api/documents", files={"file": (path.name, f, "application/pdf")})


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["documents"] == 0
    assert body["llm_configured"] is False and body["rerank_available"] is False


def test_upload_list_and_delete(client, sample_pdf):
    response = upload(client, sample_pdf)
    assert response.status_code == 201
    info = response.json()
    assert info["source"] == "handbook.pdf" and info["pages"] == 2
    assert set(info["chunks"]) == set(config.STRATEGIES)

    docs = client.get("/api/documents").json()
    assert [d["id"] for d in docs] == [info["id"]]

    assert client.delete(f"/api/documents/{info['id']}").status_code == 200
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{info['id']}").status_code == 404


def test_upload_is_idempotent(client, sample_pdf):
    first = upload(client, sample_pdf).json()
    second = upload(client, sample_pdf).json()
    assert first["id"] == second["id"]
    assert len(client.get("/api/documents").json()) == 1


def test_upload_rejects_non_pdf_and_corrupt_pdf(client, tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text("hello")
    with open(txt, "rb") as f:
        assert client.post("/api/documents", files={"file": ("notes.txt", f, "text/plain")}).status_code == 400
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not really a pdf")
    assert upload(client, broken).status_code == 400


@pytest.mark.parametrize("method", ["dense", "bm25", "hybrid"])
@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_query_returns_answer_and_right_source(client, sample_pdf, method, strategy):
    upload(client, sample_pdf)
    response = client.post("/api/query", json={
        "question": "What is the warranty period?", "method": method, "strategy": strategy, "k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Stub answer [1]."
    top = body["sources"][0]
    assert top["page"] == 1 and "warranty" in top["text"].lower()
    assert set(body["latency_ms"]) == {"retrieval", "generation", "total"}


def test_query_with_no_documents(client):
    body = client.post("/api/query", json={"question": "anything"}).json()
    assert body["sources"] == []
    assert "No relevant passages" in body["answer"]


def test_query_can_be_limited_to_a_document(client, sample_pdf):
    doc_id = upload(client, sample_pdf).json()["id"]
    hit = client.post("/api/query", json={"question": "shipping", "doc_ids": [doc_id]}).json()
    assert hit["sources"]
    miss = client.post("/api/query", json={"question": "shipping", "doc_ids": ["nope"]}).json()
    assert miss["sources"] == []


def test_query_validation(client):
    assert client.post("/api/query", json={"question": ""}).status_code == 422
    assert client.post("/api/query", json={"question": "x", "method": "magic"}).status_code == 422
    assert client.post("/api/query", json={"question": "x", "k": 0}).status_code == 422


def test_rerank_without_key_returns_503(client, sample_pdf):
    upload(client, sample_pdf)
    response = client.post("/api/query", json={"question": "warranty", "use_rerank": True})
    assert response.status_code == 503
    assert "COHERE_API_KEY" in response.json()["detail"]


def test_missing_groq_key_returns_503(client, sample_pdf, monkeypatch):
    monkeypatch.setattr(llm, "_chat", REAL_CHAT)  # undo the stub so the real key check runs
    upload(client, sample_pdf)
    response = client.post("/api/query", json={"question": "warranty period"})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_rerank_path_with_stubbed_cohere(client, sample_pdf, monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    monkeypatch.setattr(retrieval, "rerank", lambda query, chunks, top_n: list(reversed(chunks))[:top_n])
    upload(client, sample_pdf)
    response = client.post("/api/query", json={"question": "warranty", "use_rerank": True, "k": 2})
    assert response.status_code == 200
    assert len(response.json()["sources"]) <= 2
