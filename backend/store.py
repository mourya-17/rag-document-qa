"""Vector store layer: PDF ingestion and chunk access (ChromaDB)."""
import hashlib
import threading
from pathlib import Path

import chromadb
from chromadb.config import Settings

from . import config, embeddings
from .chunking import chunk_text

_client = None
_client_lock = threading.Lock()
_BATCH = 128


def reset_client() -> None:
    """Forget the cached Chroma client (used by tests when the data directory changes)."""
    global _client
    with _client_lock:
        if hasattr(_client, "close"):
            _client.close()
        _client = None


def _get_client():
    """Create the Chroma client once. FastAPI runs sync endpoints in a thread pool, so
    simultaneous first requests must not each try to open the same database."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                config.DATA_DIR.mkdir(parents=True, exist_ok=True)
                _client = chromadb.PersistentClient(
                    path=str(config.DATA_DIR / "chroma"),
                    settings=Settings(anonymized_telemetry=False),
                )
    return _client


def collection(strategy: str):
    """One collection per chunking strategy, using cosine distance."""
    if strategy not in config.STRATEGIES:
        raise ValueError(f"Unknown chunking strategy '{strategy}'. Choose from: {', '.join(config.STRATEGIES)}.")
    return _get_client().get_or_create_collection(
        f"rag_{strategy}", metadata={"hnsw:space": "cosine"}
    )


def _read_pdf(data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) for every page that has extractable text."""
    import pymupdf

    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            pages = [(n, page.get_text().strip()) for n, page in enumerate(pdf, start=1)]
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises several error types
        raise ValueError("Could not read this file as a PDF.") from exc
    return [(n, text) for n, text in pages if text]


def ingest_pdf(path) -> dict:
    """Index a PDF under every chunking strategy. Re-ingesting the same file replaces it."""
    path = Path(path)
    data = path.read_bytes()
    pages = _read_pdf(data)
    if not pages:
        raise ValueError("No extractable text found. Scanned PDFs need OCR, which is not supported yet.")

    doc_id = hashlib.sha256(data).hexdigest()[:16]
    counts = {}
    for strategy in config.STRATEGIES:
        ids, texts, metas = [], [], []
        for page, text in pages:
            for i, chunk in enumerate(chunk_text(text, strategy)):
                ids.append(f"{doc_id}:{page}:{i}")
                texts.append(chunk.text)
                metas.append({"doc_id": doc_id, "source": path.name, "page": page,
                              "start": chunk.start, "end": chunk.end})
        col = collection(strategy)
        col.delete(where={"doc_id": doc_id})
        for i in range(0, len(ids), _BATCH):
            part = slice(i, i + _BATCH)
            col.upsert(ids=ids[part], documents=texts[part], metadatas=metas[part],
                       embeddings=embeddings.embed_texts(texts[part]))
        counts[strategy] = len(ids)
    return {"id": doc_id, "source": path.name, "pages": len(pages), "chunks": counts}


def list_documents() -> list[dict]:
    data = collection(config.DEFAULT_STRATEGY).get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for meta in data["metadatas"]:
        entry = docs.setdefault(meta["doc_id"], {"id": meta["doc_id"], "source": meta["source"], "chunks": 0})
        entry["chunks"] += 1
    return sorted(docs.values(), key=lambda d: d["source"])


def delete_document(doc_id: str) -> None:
    if doc_id not in {d["id"] for d in list_documents()}:
        raise LookupError(f"No document with id '{doc_id}'.")
    for strategy in config.STRATEGIES:
        collection(strategy).delete(where={"doc_id": doc_id})


def get_chunks(strategy: str, doc_ids: list[str] | None = None) -> list[dict]:
    """All stored chunks for a strategy (optionally limited to some documents)."""
    where = {"doc_id": {"$in": list(doc_ids)}} if doc_ids else None
    data = collection(strategy).get(where=where, include=["documents", "metadatas"])
    return [{"id": i, "text": t, **m} for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])]
