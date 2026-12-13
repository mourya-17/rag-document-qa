"""Retrieval evaluation against a labelled question set.

Ground truth is page + exact quote (not a chunk id), so the same dataset can score
any chunking strategy fairly: a retrieved chunk counts as a hit when it comes from the
right source and page and contains the quote.
"""
import json
import os
import statistics
import time
from pathlib import Path

from . import config, llm, retrieval

# (retrieval method, use_rerank) pairs compared for every chunking strategy
CONFIGS = [("dense", False), ("bm25", False), ("hybrid", False), ("hybrid", True)]


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def evidence_hit(chunk: dict, evidence: dict) -> bool:
    return (
        chunk["source"] == evidence["source"]
        and chunk["page"] == evidence["page"]
        and _norm(evidence["quote"]) in _norm(chunk["text"])
    )


def score_query(retrieved: list[dict], evidence: list[dict], k: int) -> dict:
    """Hit rate, precision, recall and reciprocal rank for one question at cutoff k."""
    if k < 1:
        raise ValueError("k must be positive.")
    top = retrieved[:k]
    hits = [any(evidence_hit(c, e) for e in evidence) for c in top]
    covered = sum(any(evidence_hit(c, e) for c in top) for e in evidence)
    return {
        "hit_rate": 1.0 if any(hits) else 0.0,
        "precision": sum(hits) / k,
        "recall": covered / len(evidence),
        "mrr": next((1.0 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0),
    }


def load_dataset(path) -> list[dict]:
    """Read and validate an evaluation file (a JSON list of questions with gold evidence)."""
    examples = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(examples, list) or not examples:
        raise ValueError("The dataset must be a non-empty JSON list.")
    for n, ex in enumerate(examples, start=1):
        if not str(ex.get("question", "")).strip():
            raise ValueError(f"Example {n}: 'question' is missing.")
        evidence = ex.get("evidence")
        if not evidence:
            raise ValueError(f"Example {n}: 'evidence' needs at least one item.")
        for item in evidence:
            if not (isinstance(item.get("source"), str) and isinstance(item.get("page"), int)
                    and str(item.get("quote", "")).strip()):
                raise ValueError(f"Example {n}: each evidence item needs 'source' (str), 'page' (int) and 'quote'.")
    return examples


def run_evaluation(examples: list[dict], k: int = 5, include_rerank: bool = True,
                   judge: bool = False, progress=print) -> list[dict]:
    """Score every strategy x method combination; returns one row per configuration.

    When judge=True, the default pipeline (recursive chunking + hybrid, reranked if a
    Cohere key is available) also generates answers that are scored for faithfulness.
    """
    if k < 1:
        raise ValueError("k must be positive.")
    can_rerank = include_rerank and bool(os.getenv("COHERE_API_KEY", "").strip())
    if include_rerank and not can_rerank:
        progress("COHERE_API_KEY not set: skipping the hybrid+rerank configuration.")
    judged = (config.DEFAULT_STRATEGY, "hybrid", can_rerank)

    rows = []
    for strategy in config.STRATEGIES:
        for method, use_rerank in CONFIGS:
            if use_rerank and not can_rerank:
                continue
            label = method + ("+rerank" if use_rerank else "")
            progress(f"Evaluating {strategy} / {label} ...")
            samples, faithfulness = [], []
            for ex in examples:
                started = time.perf_counter()
                chunks = retrieval.search(ex["question"], strategy, method, k, use_rerank)
                latency = (time.perf_counter() - started) * 1000
                sample = {**score_query(chunks, ex["evidence"], k), "latency_ms": latency}
                samples.append(sample)
                if judge and (strategy, method, use_rerank) == judged:
                    answer = llm.generate_answer(ex["question"], chunks)
                    score = llm.judge_faithfulness(ex["question"], answer, chunks)
                    if score is not None:
                        faithfulness.append(score)
            rows.append({
                "strategy": strategy,
                "method": label,
                "n": len(samples),
                **{m: statistics.mean(s[m] for s in samples)
                   for m in ("hit_rate", "precision", "recall", "mrr", "latency_ms")},
                "faithfulness": statistics.mean(faithfulness) if faithfulness else None,
            })
    return rows


def format_markdown(rows: list[dict], k: int, n_questions: int) -> str:
    show_faith = any(r["faithfulness"] is not None for r in rows)
    header = ["Chunking", "Retrieval", f"Hit@{k}", f"Precision@{k}", f"Recall@{k}", "MRR", "Latency (ms)"]
    if show_faith:
        header.append("Faithfulness")
    lines = [
        f"Evaluated on {n_questions} questions, k = {k}.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for r in rows:
        cells = [r["strategy"], r["method"], f"{r['hit_rate']:.2f}", f"{r['precision']:.2f}",
                 f"{r['recall']:.2f}", f"{r['mrr']:.2f}", f"{r['latency_ms']:.0f}"]
        if show_faith:
            cells.append("" if r["faithfulness"] is None else f"{r['faithfulness']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
