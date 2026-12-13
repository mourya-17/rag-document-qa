"""Central configuration.

Everything can be overridden with environment variables or a local .env file.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Storage (looked up at call time so tests can point it elsewhere)
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))

# Models
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
COHERE_MODEL = os.getenv("COHERE_MODEL", "rerank-v3.5")

# Retrieval
STRATEGIES = ("fixed", "recursive")          # chunking strategies
METHODS = ("dense", "bm25", "hybrid")        # retrieval methods
DEFAULT_STRATEGY = "recursive"
CHUNK_SIZE = 500                             # characters
CHUNK_OVERLAP = 50                           # characters
RERANK_POOL = 20                             # candidates fetched before reranking / fusion

# Questions that need the whole document (lowest, average, how many...) get all of it, up to this size
FULL_CONTEXT_MAX_CHARS = int(os.getenv("FULL_CONTEXT_MAX_CHARS", "20000"))
MAX_CONTEXT_BATCHES = 4  # opt-in whole-document review, followed by one synthesis call

# Uploads
MAX_UPLOAD_MB = 25


class MissingKeyError(RuntimeError):
    """Raised when a feature needs an API key that is not configured."""

class LLMError(RuntimeError):
    """Raised when the language-model provider rejects or fails a request."""

def require_key(name: str) -> str:
    """Return the API key stored in environment variable `name` or raise a clear error."""
    value = os.getenv(name, "").strip()
    if not value:
        raise MissingKeyError(f"{name} is not set. Add it to your .env file.")
    return value
