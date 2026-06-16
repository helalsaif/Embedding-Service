import threading

from cachetools import LRUCache

from app.cache.base import Cache


class InMemoryCache(Cache):
    # Thread-safety: FastAPI runs sync route handlers in a threadpool, so
    # multiple /embed requests can touch this cache concurrently. cachetools
    # containers are NOT thread-safe on their own, so every access is guarded
    # by a lock. The lock is held only for the dict-level get/set (microseconds),
    # never around the embedding computation, so it is not a throughput bottleneck.
    # Swapping in a Redis-backed Cache later needs zero route changes — only this
    # class is replaced.
    def __init__(self, maxsize: int) -> None:
        self._cache: LRUCache[str, list[float]] = LRUCache(maxsize=maxsize)
        self._lock = threading.Lock()

    def get(self, key: str) -> list[float] | None:
        with self._lock:
            return self._cache.get(key)

    def set(self, key: str, vector: list[float]) -> None:
        with self._lock:
            self._cache[key] = vector
