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
- **Offline automated tests** with deterministic embeddings and simulated model responses.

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

For ranked search, hybrid retrieval and reranking start from a wider candidate pool (normally 20 chunks). Each method returns up to `k` results. BM25 can return fewer when only a few chunks match.

### Choosing an answer mode

The sidebar defaults to **Auto**. Each answer shows which method ran and why. Tick documents to limit the selection. Leaving all boxes unchecked includes every indexed PDF.

| Mode | What happens |
|---|---|
| Auto | Focused questions use ranked search. A single explicit page number selects that PDF page across the selection. Summaries, comparisons, totals and rankings trigger broader review. |
| Normal search | Always uses the chosen search method and top results limit. Useful for a quick lookup, but a sample can miss records needed for a calculation. |
| Review all pages | Always reviews all extracted text. If the selection exceeds four batches, narrow it before trying again. |

Auto uses question patterns and, for ambiguous requests, signals such as page count, headings, numeric density and table-like rows. For example, “Which entries are above 8?” can trigger a full review of a score table and a ranked search in prose. These signals are heuristics. Older indexes work without another upload.

**Cost and coverage.** Auto and Review all pages can send the entire selection to Groq. A short review uses one request. Longer reviews use up to four batches and one request to combine evidence with citations. When an Auto review exceeds this limit, the app samples passages across documents and warns about partial coverage. A missing page produces a message instead of a search on unrelated pages.

Optionally set `ROUTER_MODEL` in `.env` to a Groq model available to your account. This allows one extra classification request for certain ambiguous questions, sending the question and page count only. It is off by default. Unavailable or unrecognized classifications fall back to ranked search.

**Local arithmetic.** A complete review can calculate a sum, average, minimum or maximum in Python for a single PDF containing a clean two-column table. For example, “What is the average CGPA?” works with a `Name | CGPA` header followed by unique names and decimal values. Repeat the header on each page. The app labels local calculations. Complex tables, filters and ambiguous columns fall back to model answers.

The default text budget is 20,000 characters per batch, configurable with `FULL_CONTEXT_MAX_CHARS`. Only pages with extractable text can be reviewed. Check important totals against the cited passages because the model can still misread a table or make arithmetic errors.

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

The server tries to load the embedding model at startup. The first download is about 90 MB.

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
| Precision@k | number of correct chunks divided by k, with unfilled positions counted as misses |
| Recall@k | share of the gold evidence items found in the top k |
| MRR | average of 1 / rank of the first correct chunk |
| Faithfulness | optional (`--judge`): an LLM judge scores whether the generated answer is supported by the retrieved passages |

The command compares dense, BM25, hybrid and hybrid+rerank for each chunking strategy and prints a markdown table. Cohere trial keys are limited to about 10 rerank calls per minute, so runs that include reranking take a while (the code retries automatically); use `--no-rerank` to skip it.

### Evaluation results

Run `python -m eval.benchmark` from the repository root to reproduce this small retrieval check. It builds [two synthetic PDFs](eval/benchmark.py) in a temporary directory, verifies that each reference quote is indexed, then evaluates [ten questions](eval/benchmark.json) against eight chunks per strategy. It uses the local MiniLM embedding model and skips Cohere and Groq.

| Chunking | Retrieval | Hit@3 | Precision@3 | Recall@3 | MRR |
|---|---|---|---|---|---|
| Fixed | Dense | 1.00 | 0.40 | 1.00 | 0.93 |
| Fixed | BM25 | 0.90 | 0.37 | 0.90 | 0.85 |
| Fixed | Hybrid | 1.00 | 0.40 | 1.00 | 0.95 |
| Recursive | Dense | 1.00 | 0.40 | 1.00 | 1.00 |
| Recursive | BM25 | 0.80 | 0.33 | 0.80 | 0.80 |
| Recursive | Hybrid | 1.00 | 0.40 | 1.00 | 0.88 |

Eight questions have one relevant passage and two have two. Finding all twelve in thirty result slots gives Precision@3 of 0.40. This example measures ranked retrieval on a small corpus. It cannot establish answer accuracy or predict performance on other documents.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | status, document count, which API keys are configured |
| `GET` | `/api/documents` | list indexed documents |
| `POST` | `/api/documents` | upload and index a PDF (max 25 MB) |
| `DELETE` | `/api/documents/{id}` | remove a document |
| `POST` | `/api/query` | retrieve passages and generate a cited answer |

The optional `scope` field accepts `auto` (default), `top_k` (ranked search), `full` (one prompt in reading order) or `batched` (review all extracted text). The response reports the actual `mode` as `top_k`, `page`, `full`, `per_document` or `batched`, along with a `reason` and a `calculated` flag for local arithmetic. When an automatic review falls back to selected passages, or a one-prompt review stops early, `truncated` is true.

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
  routing.py      automatic selection of search, page lookup or review
  calculations.py local arithmetic for simple numeric tables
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
