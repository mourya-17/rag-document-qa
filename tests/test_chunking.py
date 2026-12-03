import pytest

from backend.chunking import chunk_text, fixed_chunks


def test_fixed_chunks_cover_text_with_overlap():
    text = "abcdefghij" * 120  # 1200 characters
    chunks = fixed_chunks(text, size=500, overlap=50)
    assert [(c.start, c.end) for c in chunks] == [(0, 500), (450, 950), (900, 1200)]
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[-1].end == len(text)


def test_fixed_chunks_short_text_is_single_chunk():
    chunks = fixed_chunks("short text", size=500, overlap=50)
    assert len(chunks) == 1 and chunks[0].text == "short text"


def test_fixed_chunks_rejects_bad_overlap():
    with pytest.raises(ValueError):
        fixed_chunks("text", size=100, overlap=100)


def test_recursive_chunks_respect_size():
    text = ("Sentence number one. " * 40 + "\n\n") * 5
    chunks = chunk_text(text, "recursive", size=300, overlap=30)
    assert chunks and all(len(c.text) <= 300 for c in chunks)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        chunk_text("text", "semantic")


def test_empty_text_gives_no_chunks():
    assert chunk_text("", "fixed") == []
    assert chunk_text("   \n  ", "recursive") == []
