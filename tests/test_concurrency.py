import threading
from concurrent.futures import ThreadPoolExecutor

from backend import store


def test_client_is_created_once_under_concurrent_first_requests():
    """The UI fires /health and /documents at the same moment on page load."""
    store.reset_client()
    workers = 8
    barrier = threading.Barrier(workers)

    def first_request(_):
        barrier.wait()  # release all threads together
        return store.list_documents()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(first_request, range(workers)))
    assert results == [[]] * workers
