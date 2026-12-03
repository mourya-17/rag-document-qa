"""Splitting page text into overlapping chunks."""
from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class Chunk:
    start: int   # character offset in the page text
    end: int
    text: str


def fixed_chunks(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    """Sliding window of `size` characters that advances by `size - overlap`."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")
    chunks, start, step = [], 0, size - overlap
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(Chunk(start, end, text[start:end]))
        if end == len(text):
            break
        start += step
    return chunks


def recursive_chunks(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    """Split on paragraph, then line, then sentence/word boundaries (LangChain splitter)."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True
    )
    chunks = []
    for doc in splitter.create_documents([text]):
        start = max(doc.metadata.get("start_index", 0), 0)
        chunks.append(Chunk(start, start + len(doc.page_content), doc.page_content))
    return chunks


def chunk_text(text: str, strategy: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    """Chunk `text` with the named strategy and drop whitespace-only chunks."""
    if strategy == "fixed":
        chunks = fixed_chunks(text, size, overlap)
    elif strategy == "recursive":
        chunks = recursive_chunks(text, size, overlap)
    else:
        raise ValueError(f"Unknown chunking strategy '{strategy}'. Choose from: {', '.join(config.STRATEGIES)}.")
    return [c for c in chunks if c.text.strip()]
