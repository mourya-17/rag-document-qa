from backend import config, retrieval, store
from backend.evaluation import score_query

CHUNKS = [
    {"id": "a", "text": "The warranty period is two years.", "source": "x.pdf", "page": 1},
    {"id": "b", "text": "Shipping takes five working days.", "source": "x.pdf", "page": 2},
    {"id": "c", "text": "Returns are accepted within thirty days.", "source": "x.pdf", "page": 3},
]


def test_bm25_ranks_matching_chunk_first_and_drops_non_matches():
    ranked = retrieval.bm25_rank("warranty period", CHUNKS, top_n=3)
    assert [c["id"] for c in ranked] == ["a"]


def test_bm25_empty_inputs():
    assert retrieval.bm25_rank("anything", [], top_n=5) == []
    assert retrieval.bm25_rank("zzz", CHUNKS, top_n=5) == []


def test_rrf_prefers_chunks_ranked_by_both_lists():
    dense = [CHUNKS[2], CHUNKS[0]]
    sparse = [CHUNKS[0], CHUNKS[1]]
    fused = retrieval.reciprocal_rank_fusion([dense, sparse])
    assert fused[0]["id"] == "a"
    assert {c["id"] for c in fused} == {"a", "b", "c"}


def test_score_query_hit_and_miss():
    evidence = [{"source": "x.pdf", "page": 1, "quote": "warranty period is two years"}]
    hit = score_query(CHUNKS, evidence, k=3)
    assert hit == {"hit_rate": 1.0, "precision": 1 / 3, "recall": 1.0, "mrr": 1.0}
    miss = score_query(CHUNKS[1:], evidence, k=2)
    assert miss == {"hit_rate": 0.0, "precision": 0.0, "recall": 0.0, "mrr": 0.0}


def test_score_query_requires_matching_page():
    wrong_page = [{"source": "x.pdf", "page": 2, "quote": "warranty period is two years"}]
    assert score_query(CHUNKS, wrong_page, k=3)["hit_rate"] == 0.0


def test_score_query_mrr_uses_first_hit_rank():
    evidence = [{"source": "x.pdf", "page": 3, "quote": "thirty days"}]
    assert score_query(CHUNKS, evidence, k=3)["mrr"] == 1 / 3


def test_precision_counts_missing_ranks_as_misses():
    evidence = [{"source": "x.pdf", "page": 1, "quote": "warranty period"}]
    ranked = retrieval.bm25_rank("warranty", CHUNKS, top_n=3)
    assert len(ranked) == 1
    assert score_query(ranked, evidence, k=3)["precision"] == 1 / 3
    assert score_query([], evidence, k=3)["precision"] == 0


def test_context_deduplicates_overlaps_within_each_page(monkeypatch):
    def part(doc_id, page, start, text):
        return dict(doc_id=doc_id, source="same.pdf", page=page, start=start,
                    end=start + len(text), text=text)

    chunks = [part("b", 1, 0, "abc"), part("a", 1, 2, "cde"),
              part("a", 2, 0, "xyz"), part("a", 1, 0, "abc")]
    monkeypatch.setattr(store, "get_chunks", lambda *_: chunks)
    batches, truncated = retrieval.context_batches("fixed", None, max_chars=5, limit=3)
    assert not truncated
    assert [[c["text"] for c in batch] for batch in batches] == [["abc", "de"], ["xyz"], ["abc"]]
    assert batches[0][1]["start"] == 3
    assert chunks[1]["text"] == "cde"


def test_per_document_interleaves_within_budget(monkeypatch):
    monkeypatch.setattr(config, "FULL_CONTEXT_MAX_CHARS", 9)
    monkeypatch.setattr(store, "list_documents", lambda: [{"id": d} for d in "abc"])
    monkeypatch.setattr(retrieval, "search", lambda *args: [
        {"text": args[-1][0] + str(i) + "."} for i in range(2)])
    chunks = retrieval.search_per_document("compare", "fixed", "bm25", 4, False, ["a", "c"])
    assert [c["text"] for c in chunks] == ["a0.", "c0.", "a1."]
