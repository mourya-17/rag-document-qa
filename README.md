# RAG Document Q&A

Ask questions about your own PDFs and get answers grounded in the documents, with the source passages shown. The project also includes a **retrieval evaluation harness**, so every design choice (chunking strategy, dense vs. keyword vs. hybrid search, reranking) can be measured instead of guessed.

**Stack:** Python · FastAPI · React + Vite · ChromaDB · sentence-transformers · BM25 · Cohere Rerank · Groq (gpt-oss-120b) · PyMuPDF

## Features

- **Hybrid retrieval:** dense embeddings (cosine similarity) and a from-scratch BM25 keyword ranker, merged with reciprocal rank fusion.
- **Optional reranking** of the candidate pool with the Cohere Rerank cross-encoder.
- **Two chunking strategies** (fixed-size and recursive), switchable per query.
- **Grounded answers:** gpt-oss-120b (on Groq) answers only from the retrieved passages and cites them as `[1]`, `[2]`, ...
- **Evaluation harness:** hit rate, precision, recall and MRR for every strategy × retrieval-method combination, plus an optional LLM-judge faithfulness score.
- **React chat UI:** drag-and-drop PDF upload, per-query retrieval settings, clickable `[1]` citations that open the source passage, responsive layout with automatic light/dark theme.
- **REST API** (FastAPI, interactive docs at `/docs`) and a **CLI** for ingestion and evaluation.
- **35 automated tests** that run offline (no API keys or model downloads needed).

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF upload] --> B[Extract text per page<br/>PyMuPDF]
        B --> C[Chunk<br/>fixed + recursive]
        C --> D[Embed<br/>all-MiniLM-L6-v2]
        D --> E[(ChromaDB<br/>one collection per strategy)]
    end
    subgraph Query
        Q[Question] --> F[Dense search<br/>cosine similarity]
        Q --> G[BM25 keyword search]
        E --> F
        E --> G
        F --> H[Reciprocal rank fusion]
        G --> H
        H --> I[Optional rerank<br/>Cohere]
        I --> J[Answer with citations<br/>gpt-oss-120b via Groq]
    end
```

Hybrid search and reranking both start from a wider candidate pool (20 chunks) and every method then returns exactly `k` chunks, so evaluation metrics are comparable across methods.

## Quickstart

**Requirements:** Python 3.10+, Node.js 18+, a [Groq API key](https://console.groq.com/keys) (free tier), and optionally a [Cohere API key](https://dashboard.cohere.com/api-keys) for reranking.

```bash
git clone https://github.com/mourya-17/rag-document-qa.git
cd rag-document-qa

python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

copy .env.example .env           # macOS/Linux: cp .env.example .env
# open .env and add your keys
```

**Option A: one server (simplest).** Build the UI once; FastAPI then serves it.

```bash
cd frontend && npm install && npm run build && cd ..
uvicorn backend.main:app
# open http://localhost:8000
```

**Option B: development mode** with hot reload, in two terminals.

```bash
uvicorn backend.main:app --reload          # API on http://localhost:8000 (docs at /docs)
cd frontend && npm install && npm run dev  # UI on http://localhost:5173 (proxies /api to the backend)
```

The first document you index downloads the embedding model (about 90 MB), so it takes a little longer.

## Evaluation

Retrieval quality is measured against a labelled question set. Each question lists its **gold evidence** as a source file, a page number and an exact quote:

```json
[
  {
    "question": "What is the warranty period?",
    "evidence": [{"source": "handbook.pdf", "page": 1, "quote": "The warranty period is two years."}]
  }
]
```

Because the ground truth is page + quote rather than a chunk id, one dataset scores every chunking strategy fairly: a retrieved chunk is a hit when it comes from the right page and contains the quote. Keep quotes short enough to sit inside a single chunk.

```bash
python -m backend.cli ingest path/to/handbook.pdf
python -m backend.cli evaluate eval/dataset.json --k 5 --out eval/results.md
```

| Metric | Meaning |
|---|---|
| Hit@k | share of questions with a correct chunk in the top k |
| Precision@k | share of the top k chunks that are correct |
| Recall@k | share of the gold evidence items found in the top k |
| MRR | average of 1 / rank of the first correct chunk |
| Faithfulness | optional (`--judge`): an LLM judge scores whether the generated answer is supported by the retrieved passages |

The command compares dense, BM25, hybrid and hybrid+rerank for each chunking strategy and prints a markdown table. Cohere trial keys are limited to about 10 rerank calls per minute, so runs that include reranking take a while (the code retries automatically); use `--no-rerank` to skip it.

### Evaluation results

<!-- Paste the table from eval/results.md here after running the evaluation. -->

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | status, document count, which API keys are configured |
| `GET` | `/api/documents` | list indexed documents |
| `POST` | `/api/documents` | upload and index a PDF (max 25 MB) |
| `DELETE` | `/api/documents/{id}` | remove a document |
| `POST` | `/api/query` | retrieve passages and generate a cited answer |

Example:

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the warranty period?", "method": "hybrid", "k": 5, "use_rerank": false}'
```

## Project structure

```
backend/
  config.py       settings and API-key checks
  chunking.py     fixed and recursive chunking
  embeddings.py   sentence-transformers wrapper
  store.py        PDF ingestion and ChromaDB access
  retrieval.py    dense search, BM25, rank fusion, reranking
  llm.py          answer generation and faithfulness judge (Groq)
  evaluation.py   metrics and the evaluation runner
  main.py         FastAPI app
  cli.py          `ingest` and `evaluate` commands
frontend/         React + Vite app (components, API client, styles)
eval/             example evaluation dataset
tests/            pytest suite
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite uses deterministic fake embeddings and a stubbed LLM, so it needs no API keys, no network and no model downloads. It covers chunking, BM25, rank fusion, the metrics, every API endpoint, error handling, concurrent first requests, and the evaluation runner.

## Design notes and limitations

- **BM25 is computed in memory per query** over the stored chunks. That is fine for a handful of documents but would need an inverted index (or a search engine) for a large corpus.
- **No OCR.** Scanned PDFs without a text layer are rejected with a clear error.
- **Faithfulness is a proxy.** The LLM judge is useful for comparing configurations, not a guarantee that an answer is correct.
- **Single-user, no authentication.** Intended for local use.
- **English-focused.** The default embedding and rerank models are English models.

## Ideas for later

OCR for scanned PDFs, semantic chunking, conversation memory, table-aware questions, Docker packaging.

## Author

Ratna Mourya Vardhan Reddy · IIIT Kottayam · [GitHub](https://github.com/mourya-17)
