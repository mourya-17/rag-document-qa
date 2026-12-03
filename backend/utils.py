"""Small shared helpers."""
import time


def _is_rate_limit(exc: Exception) -> bool:
    text = str(exc).lower()
    return getattr(exc, "status_code", None) == 429 or "429" in text or "rate limit" in text


def retry(fn, attempts: int = 4, base_delay: float = 6.0):
    """Call fn(); retry with exponential backoff only when the API reports a rate limit.

    Free-tier keys (Groq, Cohere trial) are rate limited, which matters most during
    evaluation runs that make many calls in a row. Other errors are raised immediately.
    """
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below unless it is a rate limit
            if attempt == attempts - 1 or not _is_rate_limit(exc):
                raise
            time.sleep(base_delay * (2 ** attempt))
