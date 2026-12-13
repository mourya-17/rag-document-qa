"""Retrieval: dense (embeddings), sparse (BM25), hybrid (reciprocal rank fusion) and reranking."""
import math
import re
from collections import Counter
from itertools import zip_longest

from . import config, embeddings, store
from .utils import retry

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def bm25_rank(query: str, chunks: list[dict], top_n: int, k1: float = 1.5, b: float = 0.75) -> list[dict]:
    """Okapi BM25 over the given chunks. Chunks with no query-term overlap are dropped."""
    if not chunks:
        return []
    docs = [tokenize(c["text"]) for c in chunks]
    n = len(docs)
    avg_len = (sum(len(d) for d in docs) / n) or 1.0
    doc_freq = Counter(term for d in docs for term in set(d))
    query_terms = set(tokenize(query))

    ranked = []
    for chunk, tokens in zip(chunks, docs):
        tf = Counter(tokens)
        score = 0.0
        for term in query_terms:
            if tf[term] == 0:
                continue
            idf = math.log(1 + (n - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            score += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(tokens) / avg_len))
        if score > 0:
            ranked.append({**chunk, "score": score})
    ranked.sort(key=lambda c: c["score"], reverse=True)
    return ranked[:top_n]


def reciprocal_rank_fusion(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    """Merge several ranked lists: each chunk scores the sum of 1 / (k + rank) over the lists."""
    scores: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk["id"]] = scores.get(chunk["id"], 0.0) + 1.0 / (k + rank)
            by_id.setdefault(chunk["id"], chunk)
    order = sorted(scores, key=scores.get, reverse=True)
    return [{**by_id[i], "score": scores[i]} for i in order]


def dense_search(query: str, strategy: str, top_n: int, doc_ids: list[str] | None = None) -> list[dict]:
    """Nearest chunks by cosine similarity (score = 1 - cosine distance)."""
    col = store.collection(strategy)
    where = {"doc_id": {"$in": list(doc_ids)}} if doc_ids else None
    available = len(col.get(where=where, include=[])["ids"])
    if available == 0:
        return []
    result = col.query(
        query_embeddings=embeddings.embed_texts([query]),
        n_results=min(top_n, available),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"id": i, "text": t, **m, "score": 1.0 - d}
        for i, t, m, d in zip(result["ids"][0], result["documents"][0],
                              result["metadatas"][0], result["distances"][0])
    ]


def rerank(query: str, chunks: list[dict], top_n: int) -> list[dict]:
    """Reorder candidates with the Cohere Rerank cross-encoder and keep the best `top_n`."""
    if not chunks:
        return []
    api_key = config.require_key("COHERE_API_KEY")
    import cohere

    client = cohere.ClientV2(api_key=api_key)
    response = retry(lambda: client.rerank(
        model=config.COHERE_MODEL,
        query=query,
        documents=[c["text"] for c in chunks],
        top_n=min(top_n, len(chunks)),
    ))
    return [{**chunks[r.index], "score": r.relevance_score} for r in response.results]


def search(query: str, strategy: str = config.DEFAULT_STRATEGY, method: str = "hybrid",
           k: int = 5, use_rerank: bool = False, doc_ids: list[str] | None = None) -> list[dict]:
    """Return the top-k chunks for `query`.

    Hybrid retrieval and reranking both start from a wider candidate pool
    (max(k, RERANK_POOL)). A small corpus or sparse matches can yield fewer than k.
    """
    if method not in config.METHODS:
        raise ValueError(f"Unknown retrieval method '{method}'. Choose from: {', '.join(config.METHODS)}.")
    if use_rerank:
        config.require_key("COHERE_API_KEY")  # fail fast, before any retrieval work

    pool = max(k, config.RERANK_POOL) if (use_rerank or method == "hybrid") else k
    if method == "dense":
        candidates = dense_search(query, strategy, pool, doc_ids)
    elif method == "bm25":
        candidates = bm25_rank(query, store.get_chunks(strategy, doc_ids), pool)
    else:
        dense = dense_search(query, strategy, pool, doc_ids)
        sparse = bm25_rank(query, store.get_chunks(strategy, doc_ids), pool)
        candidates = reciprocal_rank_fusion([dense, sparse])[:pool]

    return rerank(query, candidates, k) if use_rerank else candidates[:k]

# Questions about a whole table or document cannot be answered from a few top-k passages:
# the row holding the minimum or maximum may not be among them.
_AGGREGATE = re.compile(
    r"\b(lowest|highest|least|most|minimum|maximum|average|mean|total|sum|how many|count|"
    r"top|bottom|best|worst|rank\w*|list all|every|each)\b",
    re.IGNORECASE,
)

_CROSS_DOC = re.compile(
    r"\b(both|compare|comparison|difference|differences|common|identical|same|similar|between|across|overlap)\b",
    re.IGNORECASE,
)

def needs_full_context(question: str) -> bool:
    return bool(_AGGREGATE.search(question) or _CROSS_DOC.search(question))


def context_batches(strategy: str, doc_ids: list[str] | None, max_chars: int,
                    limit: int) -> tuple[list[list[dict]], bool]:
    """Pack page text in reading order, counting overlapping spans only once."""
    chunks = sorted(store.get_chunks(strategy, doc_ids),
                    key=lambda c: (c["source"], c["doc_id"], c["page"], c["start"]))
    batches = [[]]
    size = 0
    previous_page, end = None, 0
    for chunk in chunks:
        page = (chunk["doc_id"], chunk["page"])
        start = max(chunk["start"], end) if previous_page == page else chunk["start"]
        if start >= chunk["end"]:
            continue
        text = chunk["text"][start - chunk["start"]:]
        if size + len(text) > max_chars:
            if len(batches) == limit or len(text) > max_chars:
                return batches, True
            batches.append([])
            size = 0
        batches[-1].append({**chunk, "start": start, "text": text, "score": 1.0})
        size += len(text)
        previous_page, end = page, chunk["end"]
    return batches, False


def full_context(strategy: str, doc_ids: list[str] | None, max_chars: int) -> tuple[list[dict], bool]:
    batches, truncated = context_batches(strategy, doc_ids, max_chars, limit=1)
    return batches[0], truncated


def search_per_document(query: str, strategy: str, method: str, k: int, use_rerank: bool,
                        doc_ids: list[str] | None = None) -> list[dict]:
    """Interleave documents by rank so a large document cannot consume the budget first."""
    docs = [d["id"] for d in store.list_documents() if not doc_ids or d["id"] in doc_ids]
    if not docs:
        return []
    budget = config.FULL_CONTEXT_MAX_CHARS
    target = max(k, budget // config.CHUNK_SIZE)
    per_doc = max(1, math.ceil(target / len(docs)))
    rankings = [search(query, strategy, method, per_doc, use_rerank, [doc_id]) for doc_id in docs]
    results = []
    for row in zip_longest(*rankings):
        for chunk in row:
            if chunk and len(chunk["text"]) <= budget:
                results.append(chunk)
                budget -= len(chunk["text"])
    return results
