"""Shared fixtures: isolated data directory, deterministic fake embeddings, stubbed LLM."""
import hashlib
import re

import pymupdf
import numpy as np
import pytest

from backend import config, embeddings, llm, store

DIM = 256


def fake_embed(texts):
    """Hashed bag-of-words vectors: deterministic, offline, and similar texts get similar vectors."""
    out = []
    for text in texts:
        vec = np.zeros(DIM)
        for token in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM] += 1
        out.append((vec / (np.linalg.norm(vec) or 1.0)).tolist())
    return out


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    store.reset_client()
    monkeypatch.setattr(embeddings, "embed_texts", fake_embed)
    monkeypatch.setattr(llm, "_chat", lambda system, user: "Stub answer [1].")
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    yield
    store.reset_client()


PAGES = [
    "The warranty period is two years. It covers manufacturing defects only and "
    "does not cover accidental damage, water damage or normal wear and tear. "
    "To claim, contact the support team with your proof of purchase.\n\n"
    "Returns are accepted within thirty days of purchase if the item is unused.",
    "Shipping takes five working days inside the country. International orders "
    "need up to three weeks and customs duties are paid by the buyer.",
]


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "handbook.pdf"
    doc = pymupdf.open()
    for text in PAGES:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path
