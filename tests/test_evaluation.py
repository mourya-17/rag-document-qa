import json

import pytest

from backend import cli, evaluation, retrieval, store

EXAMPLES = [
    {"question": "What is the warranty period?",
     "evidence": [{"source": "handbook.pdf", "page": 1, "quote": "The warranty period is two years."}]},
    {"question": "How long does shipping take inside the country?",
     "evidence": [{"source": "handbook.pdf", "page": 2, "quote": "Shipping takes five working days"}]},
]


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_cutoffs_are_rejected_before_retrieval(k):
    with pytest.raises(ValueError, match="positive"):
        evaluation.run_evaluation(EXAMPLES, k=k)
    with pytest.raises(ValueError, match="positive"):
        evaluation.score_query([], EXAMPLES[0]["evidence"], k=k)


def test_run_evaluation_without_rerank_key(sample_pdf):
    store.ingest_pdf(sample_pdf)
    messages = []
    rows = evaluation.run_evaluation(EXAMPLES, k=3, progress=messages.append)
    assert len(rows) == 6  # 2 strategies x (dense, bm25, hybrid)
    assert any("skipping" in m for m in messages)
    bm25_rows = [r for r in rows if r["method"] == "bm25"]
    assert all(r["hit_rate"] == 1.0 for r in bm25_rows)
    assert all(0.0 <= r[m] <= 1.0 for r in rows for m in ("hit_rate", "precision", "recall", "mrr"))
    assert all(r["faithfulness"] is None for r in rows)


def test_run_evaluation_with_rerank_and_judge(sample_pdf, monkeypatch):
    store.ingest_pdf(sample_pdf)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    monkeypatch.setattr(retrieval, "rerank", lambda query, chunks, top_n: chunks[:top_n])
    monkeypatch.setattr("backend.llm.judge_faithfulness", lambda q, a, c: 0.8)
    monkeypatch.setattr("backend.llm.generate_answer", lambda q, c: "answer")
    rows = evaluation.run_evaluation(EXAMPLES, k=3, judge=True, progress=lambda m: None)
    assert len(rows) == 8
    judged = [r for r in rows if r["faithfulness"] is not None]
    assert len(judged) == 1
    assert judged[0]["strategy"] == "recursive" and judged[0]["method"] == "hybrid+rerank"
    assert judged[0]["faithfulness"] == pytest.approx(0.8)


def test_rerank_configuration_is_scored_at_same_k(sample_pdf, monkeypatch):
    """Reranked results must contain k chunks, like every other method (fair comparison)."""
    store.ingest_pdf(sample_pdf)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    seen = {}

    def fake_rerank(query, chunks, top_n):
        seen["pool"], seen["top_n"] = len(chunks), top_n
        return chunks[:top_n]

    monkeypatch.setattr(retrieval, "rerank", fake_rerank)
    results = retrieval.search("warranty", "recursive", "hybrid", k=2, use_rerank=True)
    assert len(results) == 2 and seen["top_n"] == 2


def test_load_dataset_validation(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(EXAMPLES))
    assert len(evaluation.load_dataset(good)) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"question": "q", "evidence": []}]))
    with pytest.raises(ValueError):
        evaluation.load_dataset(bad)
    empty_question = tmp_path / "empty.json"
    empty_question.write_text(json.dumps([{"question": " ", "evidence": [{"source": "a", "page": 1, "quote": "b"}]}]))
    with pytest.raises(ValueError):
        evaluation.load_dataset(empty_question)


def test_format_markdown():
    rows = [{"strategy": "fixed", "method": "dense", "n": 2, "hit_rate": 0.5, "precision": 0.1,
             "recall": 0.5, "mrr": 0.4, "latency_ms": 12.3, "faithfulness": None}]
    table = evaluation.format_markdown(rows, k=5, n_questions=2)
    assert "| fixed | dense | 0.50 | 0.10 | 0.50 | 0.40 | 12 |" in table
    assert "Faithfulness" not in table


def test_cli_ingest_and_evaluate(sample_pdf, tmp_path, capsys):
    assert cli.main(["ingest", str(sample_pdf)]) == 0
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(EXAMPLES))
    out = tmp_path / "results.md"
    assert cli.main(["evaluate", str(dataset), "--k", "3", "--no-rerank", "--out", str(out)]) == 0
    assert "| recursive | hybrid |" in out.read_text()
    assert cli.main(["ingest", str(tmp_path / "missing.pdf")]) == 1
