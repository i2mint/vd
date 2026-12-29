"""
Shared helpers for backend adapters.

Small, adapter-agnostic utilities used across several backends: turning a raw
distance into a "higher-is-better" score, and applying the canonical metadata
filter client-side for backends whose native filtering is absent or weaker
than ``vd``'s filter language.
"""

from __future__ import annotations

import warnings
from typing import Any, Awaitable, Callable, Iterable, Optional

from vd.base import Filter, SearchResult
from vd.filters import matches_filter

#: When a backend must filter client-side, fetch this many times ``limit``
#: candidates from the index first, so post-filtering still returns a full page.
OVERFETCH_FACTOR = 10

#: How many candidates one filtered search reads before it settles for the matches it
#: has, and says so. (Also the most that several servers return for one query.)
MAX_FILTERED_CANDIDATES = 10_000


def score_from_distance(distance: float, metric: str) -> float:
    """
    Convert a raw backend distance to ``vd``'s canonical similarity score.

    Reference implementation of the cross-backend score contract documented
    in :mod:`vd.base` ("Score semantics"): every ``SearchResult`` ``score``
    is **higher-is-better** on a per-metric canonical scale, so fusion /
    dedup / threshold logic works the same way across adapters.

    Per-metric output:

    ============  ===============================  ======================
    metric        formula                          range
    ============  ===============================  ======================
    ``cosine``    ``1 - distance``                 ``[-1, 1]``
    ``dot``       ``-distance``                    ``(-inf, +inf)``
    ``l2``        ``1 / (1 + distance)``           ``(0, 1]``
    ============  ===============================  ======================

    Adapters whose backend already returns a higher-is-better number on a
    *different* per-metric scale (Elasticsearch kNN ``_score``, MongoDB
    Atlas ``vectorSearchScore``, Pinecone ``match.score``) **do not** route
    through this helper — they pass the native score through and document
    the deviation. Adapters whose backend returns a lower-is-better distance
    (Chroma, DuckDB, FAISS L2, LanceDB, Milvus L2, pgvector, Redis,
    sqlite-vec, Turbopuffer, Weaviate) call this helper to canonicalize.

    Parameters
    ----------
    distance : float
        The backend's raw distance (lower = closer). For ``dot``, this is
        the convention some backends use of negating the inner product so
        that "distance" sorts the same way; for ``cosine``, the cosine
        distance in ``[0, 2]``; for ``l2``, the Euclidean (or squared
        Euclidean) distance in ``[0, +inf)``.
    metric : str
        ``"cosine"``, ``"dot"``, or ``"l2"``. Unknown metrics fall through
        to the ``l2`` formula so the result is at least bounded.

    Examples
    --------
    >>> score_from_distance(0.0, 'cosine')
    1.0
    >>> round(score_from_distance(1.0, 'l2'), 3)
    0.5
    >>> score_from_distance(-0.7, 'dot')
    0.7
    """
    if metric == "cosine":
        # Cosine distance is in [0, 2]; similarity = 1 - distance ∈ [-1, 1].
        return 1.0 - distance
    if metric == "dot":
        # Many backends report negative inner product as the "distance" so
        # the smallest "distance" is the most similar; un-negate to recover
        # the raw inner product (vd's canonical dot score).
        return -distance
    # l2 (and any unknown): squash a non-negative distance into (0, 1].
    return 1.0 / (1.0 + distance)


def overfetch_limit(limit: int, filter: Optional[Filter]) -> int:
    """Return how many candidates to fetch: ``limit``, or more if filtering."""
    return limit * OVERFETCH_FACTOR if filter else limit


def apply_client_filter(
    results: Iterable[SearchResult],
    filter: Optional[Filter],
    *,
    limit: int,
) -> list[SearchResult]:
    """
    Keep the first ``limit`` results whose metadata satisfies ``filter``.

    For backends that cannot filter natively (FAISS) or whose native filtering
    does not cover the full ``vd`` filter language: over-fetch, then filter
    here against the canonical evaluator so semantics match every other backend.
    ``filter`` can also be a function of the metadata.
    """
    out: list[SearchResult] = []
    for result in results:
        metadata = result.get("metadata") or {}
        if filter and not (
            filter(metadata) if callable(filter) else matches_filter(metadata, filter)
        ):
            continue
        out.append(result)
        if len(out) >= limit:
            break
    return out


def _first_fetch(limit: int, filter: Optional[Filter], most: Optional[int]) -> int:
    """How many candidates to ask for first; ``most`` is what the engine allows."""
    fetch = overfetch_limit(limit, filter)
    return fetch if most is None or not filter else max(limit, min(fetch, most))


def _next_fetch(
    fetch: int, n_candidates: int, n_hits: int, *, limit: int, most: Optional[int]
) -> Optional[int]:
    """How many candidates to ask for next, or ``None`` when the search is over."""
    if n_hits >= limit or n_candidates < fetch:  # a full page, or nothing left to read
        return None
    if most is None:
        most = MAX_FILTERED_CANDIDATES
    if fetch >= most:
        warnings.warn(
            f"This filtered search read the {n_candidates} nearest documents and found "
            f"{n_hits} of the {limit} matches it was asked for; there may be more "
            "further away. A backend that filters natively (qdrant, chroma) finds them.",
            stacklevel=4,
        )
        return None
    return min(fetch * OVERFETCH_FACTOR, most)


def warn_not_read_on(error: Exception) -> None:
    """Say that a search returns what it has, since asking for more failed."""
    warnings.warn(
        f"This filtered search could not read on ({type(error).__name__}: {error}); "
        "there may be more matches further away.",
        stacklevel=4,
    )


def filtered_search(
    candidates: Callable[[int], list[SearchResult]],
    filter: Optional[Filter],
    *,
    limit: int,
    most: Optional[int] = None,
) -> list[SearchResult]:
    """
    The ``limit`` best results that satisfy ``filter``, reading as far as it takes.

    For backends that filter client-side. ``candidates(n)`` returns the ``n`` nearest
    documents, best first, or fewer when there are no more. It is asked again for
    :data:`OVERFETCH_FACTOR` times as many while the page is not full, so that a rare
    match far down the ranking is found, as the memory backend finds it. It gives up,
    with a warning, at ``most`` candidates: what the engine allows for one query, by
    default :data:`MAX_FILTERED_CANDIDATES`. When asking for more fails, it warns and
    returns what it has. Without a filter it asks once.

    >>> def candidates(n):
    ...     docs = [{"id": i, "metadata": {"rare": i == 700}} for i in range(1000)]
    ...     return docs[:n]
    >>> [hit["id"] for hit in filtered_search(candidates, {"rare": True}, limit=1)]
    [700]
    """
    fetch, hits = _first_fetch(limit, filter, most), None
    while True:
        try:
            found = candidates(fetch)
        except Exception as error:
            if hits is None:
                raise
            warn_not_read_on(error)
            return hits
        hits = apply_client_filter(found, filter, limit=limit)
        if not filter:
            return hits
        following = _next_fetch(fetch, len(found), len(hits), limit=limit, most=most)
        if following is None:
            return hits
        fetch = following


async def filtered_search_async(
    candidates: Callable[[int], Awaitable[list[SearchResult]]],
    filter: Optional[Filter],
    *,
    limit: int,
    most: Optional[int] = None,
) -> list[SearchResult]:
    """:func:`filtered_search` for a ``candidates`` that is awaited."""
    fetch, hits = _first_fetch(limit, filter, most), None
    while True:
        try:
            found = await candidates(fetch)
        except Exception as error:
            if hits is None:
                raise
            warn_not_read_on(error)
            return hits
        hits = apply_client_filter(found, filter, limit=limit)
        if not filter:
            return hits
        following = _next_fetch(fetch, len(found), len(hits), limit=limit, most=most)
        if following is None:
            return hits
        fetch = following


def coerce_metadata(metadata: Any) -> dict:
    """Return a plain ``dict`` for storage, treating ``None`` as ``{}``."""
    return dict(metadata) if metadata else {}
