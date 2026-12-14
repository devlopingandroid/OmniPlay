"""Bounded thread-safe retrieval caches for query vectors and authorized KB matrices."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from uuid import UUID

import numpy as np

from backend.core.config import Settings, get_settings


@dataclass(frozen=True)
class CachedChunkRecord:
    """Immutable chunk and document metadata aligned by row index with the KB matrix."""

    knowledge_base_id: UUID
    document_id: UUID
    document_name: str
    chunk_id: UUID
    chunk_index: int
    page_start: int | None
    page_end: int | None
    section_heading: str | None
    chunk_text: str
    token_count: int
    content_hash: str


@dataclass(frozen=True)
class CachedKBVectors:
    """Cached normalized Float32 vector matrix and immutable chunk metadata for one KB."""

    cache_key: tuple[object, ...]
    owner_id: UUID
    kb_id: UUID
    matrix: np.ndarray
    chunks: tuple[CachedChunkRecord, ...]
    byte_size: int


class KnowledgeCache:
    """Thread-safe LRU cache bounded by entry count (queries) and memory bytes (KB matrices)."""

    def __init__(
        self,
        *,
        max_matrix_bytes: int = 32 * 1024 * 1024,
        max_query_entries: int = 128,
    ) -> None:
        self._max_matrix_bytes = max(0, int(max_matrix_bytes))
        self._max_query_entries = max(0, int(max_query_entries))
        self._lock = threading.Lock()
        self._query_cache: OrderedDict[tuple[object, ...], np.ndarray] = OrderedDict()
        self._kb_cache: OrderedDict[tuple[object, ...], CachedKBVectors] = OrderedDict()
        self._current_matrix_bytes: int = 0
        self._query_hits: int = 0
        self._query_misses: int = 0
        self._kb_hits: int = 0
        self._kb_misses: int = 0

    def get_query_vector(self, key: tuple[object, ...]) -> np.ndarray | None:
        """Return a cached normalized query vector if present, refreshing LRU order."""
        if self._max_query_entries <= 0:
            return None
        with self._lock:
            vec = self._query_cache.get(key)
            if vec is None:
                self._query_misses += 1
                return None
            self._query_cache.move_to_end(key)
            self._query_hits += 1
            return vec

    def put_query_vector(self, key: tuple[object, ...], vector: np.ndarray) -> None:
        """Store a normalized Float32 query vector bounded by `max_query_entries`."""
        if self._max_query_entries <= 0:
            return
        arr = np.array(vector, dtype="<f4", copy=True).reshape(-1)
        arr.setflags(write=False)
        with self._lock:
            self._query_cache[key] = arr
            self._query_cache.move_to_end(key)
            while len(self._query_cache) > self._max_query_entries:
                self._query_cache.popitem(last=False)

    def get_kb_vectors(self, key: tuple[object, ...]) -> CachedKBVectors | None:
        """Return cached KB vectors for an exact tenant + doc snapshot + model key."""
        if self._max_matrix_bytes <= 0:
            return None
        with self._lock:
            entry = self._kb_cache.get(key)
            if entry is None:
                self._kb_misses += 1
                return None
            self._kb_cache.move_to_end(key)
            self._kb_hits += 1
            return entry

    def put_kb_vectors(self, entry: CachedKBVectors) -> bool:
        """Store a KB matrix entry when its memory footprint fits within `max_matrix_bytes`."""
        if self._max_matrix_bytes <= 0 or entry.byte_size > self._max_matrix_bytes:
            return False

        # Evict any older snapshots for the same (owner_id, kb_id) proactively.
        with self._lock:
            stale_keys = [
                k
                for k, v in self._kb_cache.items()
                if v.owner_id == entry.owner_id and v.kb_id == entry.kb_id and k != entry.cache_key
            ]
            for stale_key in stale_keys:
                removed = self._kb_cache.pop(stale_key)
                self._current_matrix_bytes -= removed.byte_size

            existing = self._kb_cache.pop(entry.cache_key, None)
            if existing is not None:
                self._current_matrix_bytes -= existing.byte_size

            while (
                self._kb_cache
                and self._current_matrix_bytes + entry.byte_size > self._max_matrix_bytes
            ):
                _, evicted = self._kb_cache.popitem(last=False)
                self._current_matrix_bytes -= evicted.byte_size

            if self._current_matrix_bytes + entry.byte_size <= self._max_matrix_bytes:
                self._kb_cache[entry.cache_key] = entry
                self._current_matrix_bytes += entry.byte_size
                return True
            return False

    def invalidate_knowledge_base(self, kb_id: UUID) -> int:
        """Evict all cached vector entries associated with `kb_id` immediately."""
        removed_count = 0
        with self._lock:
            keys = [k for k, v in self._kb_cache.items() if v.kb_id == kb_id]
            for key in keys:
                removed = self._kb_cache.pop(key)
                self._current_matrix_bytes = max(
                    0, self._current_matrix_bytes - removed.byte_size
                )
                removed_count += 1
        return removed_count

    def invalidate_owner(self, owner_id: UUID) -> int:
        """Evict all cached KB entries belonging to `owner_id`."""
        removed_count = 0
        with self._lock:
            keys = [k for k, v in self._kb_cache.items() if v.owner_id == owner_id]
            for key in keys:
                removed = self._kb_cache.pop(key)
                self._current_matrix_bytes = max(
                    0, self._current_matrix_bytes - removed.byte_size
                )
                removed_count += 1
        return removed_count

    def clear(self) -> None:
        """Clear all cached query vectors and KB vector matrices."""
        with self._lock:
            self._query_cache.clear()
            self._kb_cache.clear()
            self._current_matrix_bytes = 0
            self._query_hits = 0
            self._query_misses = 0
            self._kb_hits = 0
            self._kb_misses = 0

    def stats(self) -> dict[str, int]:
        """Return current cache utilization and hit/miss counters."""
        with self._lock:
            return {
                "query_entries": len(self._query_cache),
                "kb_entries": len(self._kb_cache),
                "matrix_bytes": self._current_matrix_bytes,
                "max_matrix_bytes": self._max_matrix_bytes,
                "query_hits": self._query_hits,
                "query_misses": self._query_misses,
                "kb_hits": self._kb_hits,
                "kb_misses": self._kb_misses,
            }


_CACHE_LOCK = threading.Lock()
_SHARED_CACHE: KnowledgeCache | None = None


def get_shared_knowledge_cache(settings: Settings | None = None) -> KnowledgeCache:
    """Return process-wide shared bounded KnowledgeCache configured from Settings."""
    global _SHARED_CACHE
    with _CACHE_LOCK:
        if _SHARED_CACHE is None:
            active = settings or get_settings()
            _SHARED_CACHE = KnowledgeCache(
                max_matrix_bytes=active.RETRIEVAL_CACHE_MAX_BYTES,
                max_query_entries=active.RETRIEVAL_QUERY_CACHE_MAX_ENTRIES,
            )
        return _SHARED_CACHE


def reset_shared_knowledge_cache() -> None:
    """Reset the shared cache instance cleanly (primarily for isolated tests)."""
    global _SHARED_CACHE
    with _CACHE_LOCK:
        if _SHARED_CACHE is not None:
            _SHARED_CACHE.clear()
        _SHARED_CACHE = None
