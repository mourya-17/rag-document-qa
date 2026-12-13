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
    assert body["mode"] == "top_k" and body["truncated"] is False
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


def test_auto_full_and_explicit_top_k(client, sample_pdf):
    upload(client, sample_pdf)
    payload = {"question": "How many years is the warranty?", "k": 1}
    full = client.post("/api/query", json=payload).json()
    assert full["mode"] == "full" and not full["truncated"]
    assert [c["page"] for c in full["sources"]] == [1, 2]
    ranked = client.post("/api/query", json={**payload, "scope": "top_k"}).json()
    assert ranked["mode"] == "top_k" and len(ranked["sources"]) == 1


@pytest.mark.parametrize("scope,mode", [("auto", "per_document"), ("full", "full")])
def test_partial_coverage_is_reported(client, sample_pdf, monkeypatch, scope, mode):
    upload(client, sample_pdf)
    monkeypatch.setattr(config, "FULL_CONTEXT_MAX_CHARS", 300)
    prompts = []
    monkeypatch.setattr(llm, "_chat", lambda system, user: prompts.append(system) or "Partial.")
    body = client.post("/api/query", json={
        "question": "How many years is the warranty?", "scope": scope, "method": "bm25"}).json()
    assert body["mode"] == mode and body["truncated"] is True
    assert len(body["sources"]) == 1
    assert len(prompts) == 1 and "only part" in prompts[0]


def test_batched_review_includes_last_page_and_preserves_citations(client, sample_pdf, monkeypatch):
    doc_id = upload(client, sample_pdf).json()["id"]
    monkeypatch.setattr(config, "FULL_CONTEXT_MAX_CHARS", 300)
    prompts = []
    replies = iter(["Warranty [1].", "Five days [2].", "Five days [2]."])

    def chat(system, user):
        prompts.append(user)
        return next(replies)

    monkeypatch.setattr(llm, "_chat", chat)
    body = client.post("/api/query", json={
        "question": "Shipping time?", "scope": "batched", "doc_ids": [doc_id], "k": 1}).json()
    assert body["mode"] == "batched" and not body["truncated"]
    assert [c["page"] for c in body["sources"]] == [1, 2]
    assert "[1] (handbook.pdf, page 1)" in prompts[0]
    assert "[2] (handbook.pdf, page 2)" in prompts[1]
    assert "Warranty [1]." in prompts[2] and "Five days [2]." in prompts[2]
    assert body["answer"] == "Five days [2]."


def test_batched_review_rejects_incomplete_selection_before_calling_model(client, sample_pdf, monkeypatch):
    upload(client, sample_pdf)
    monkeypatch.setattr(config, "FULL_CONTEXT_MAX_CHARS", 300)
    monkeypatch.setattr(config, "MAX_CONTEXT_BATCHES", 1)
    monkeypatch.setattr(llm, "_chat", lambda *_: pytest.fail("unexpected model call"))
    response = client.post("/api/query", json={"question": "Count rows", "scope": "batched"})
    assert response.status_code == 422 and "too long" in response.json()["detail"]


@pytest.mark.parametrize("replies", [
    ["Wrong batch [2]."],
    ["No relevant data.", "Shipping [2].", "Unsupported [1]."],
])
def test_batched_review_rejects_unsupported_citations(client, sample_pdf, monkeypatch, replies):
    upload(client, sample_pdf)
    monkeypatch.setattr(config, "FULL_CONTEXT_MAX_CHARS", 300)
    responses = iter(replies)
    monkeypatch.setattr(llm, "_chat", lambda *_: next(responses))
    response = client.post("/api/query", json={"question": "Shipping?", "scope": "batched"})
    assert response.status_code == 502 and "cited" in response.json()["detail"]
