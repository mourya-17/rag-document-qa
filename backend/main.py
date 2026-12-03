"""FastAPI application: document management and question answering.

The JSON API lives under /api. If the React app has been built (frontend/dist),
it is served from / so the whole project runs from one command.
"""
import os
import tempfile
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, llm, retrieval, store

app = FastAPI(
    title="RAG Document Q&A",
    version="2.0.0",
    description="Upload PDFs and ask questions. Answers come from retrieved passages, with sources.",
)
api = APIRouter(prefix="/api")


@app.exception_handler(config.MissingKeyError)
def missing_key_handler(_request, exc: config.MissingKeyError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})

@app.exception_handler(config.LLMError)
def llm_error_handler(_request, exc: config.LLMError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})

class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    strategy: Literal["fixed", "recursive"] = "recursive"
    method: Literal["dense", "bm25", "hybrid"] = "hybrid"
    k: int = Field(default=5, ge=1, le=20)
    use_rerank: bool = False
    doc_ids: list[str] | None = None
    scope: Literal["auto", "top_k", "full"] = "auto"


@api.get("/health")
def health():
    return {
        "status": "ok",
        "documents": len(store.list_documents()),
        "llm_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "rerank_available": bool(os.getenv("COHERE_API_KEY", "").strip()),
    }


@api.get("/documents")
def list_documents():
    return store.list_documents()


@api.post("/documents", status_code=201)
def upload_document(file: UploadFile = File(...)):
    name = Path((file.filename or "").replace("\\", "/")).name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        try:
            return store.ingest_pdf(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@api.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    try:
        store.delete_document(doc_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": doc_id}


@api.post("/query")
def query(req: QueryRequest):
    started = time.perf_counter()
    use_full = req.scope == "full" or (req.scope == "auto" and retrieval.needs_full_context(req.question))
    if use_full:
        chunks, truncated = retrieval.full_context(req.strategy, req.doc_ids, config.FULL_CONTEXT_MAX_CHARS)
    else:
        chunks, truncated = retrieval.search(req.question, req.strategy, req.method, req.k, req.use_rerank, req.doc_ids), False
    retrieved = time.perf_counter()
    answer = llm.generate_answer(req.question, chunks)
    finished = time.perf_counter()
    return {
        "answer": answer,
        "sources": chunks,
        "mode": "full" if use_full else "top_k",
        "truncated": truncated,
        "latency_ms": {
            "retrieval": round((retrieved - started) * 1000, 1),
            "generation": round((finished - retrieved) * 1000, 1),
            "total": round((finished - started) * 1000, 1),
        },
    }


app.include_router(api)

# Serve the built React app (npm run build) from the same server, if present.
_dist = config.ROOT / "frontend" / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")
