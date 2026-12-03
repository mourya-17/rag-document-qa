"""Text embeddings (sentence-transformers). The model is loaded lazily on first use."""
from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return L2-normalised embeddings, so cosine similarity equals the dot product."""
    if not texts:
        return []
    vectors = _model().encode(
        texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False
    )
    return vectors.tolist()
