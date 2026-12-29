"""
Elasticsearch backend.

Elasticsearch is a distributed, REST-based search and analytics engine that
gained native vector search via the ``dense_vector`` field type. Since version
8.x the default index structure is HNSW (``int8_hnsw``), switching to
binary-quantized HNSW (``bbq_hnsw``) for vectors of 384 dims or more in 8.18+.
Hybrid search (BM25 + kNN) is supported natively via the RRF retriever (GA in
8.8+).

This adapter maps a ``vd`` collection onto one Elasticsearch index of the same
name. The index mapping is created lazily on the first write (deferred until the
vector dimension is known, mirroring the Qdrant and FAISS adapters). Metadata
filtering is applied **client-side** — the full canonical ``vd`` filter
language is supported without any translation to ES query DSL.

Mapping layout per index::

    {
        "properties": {
            "embedding": {"type": "dense_vector", "dims": D, "index": True, "similarity": ...},
            "text":      {"type": "text"},
            "metadata":  {"type": "object", "enabled": False},
        }
    }

ES index-name constraints: index names **must be lowercase**. This adapter
does **not** silently mangle names — pass lowercase names or Elasticsearch will
raise a ``RequestError``.

Requires: ``pip install elasticsearch``
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Iterator, Optional

try:
    from elasticsearch import Elasticsearch, NotFoundError
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "The elasticsearch backend needs the 'elasticsearch' package. "
        "Install with: pip install elasticsearch"
    ) from e

from vd.backends._helpers import filtered_search, filtered_search_async
from vd.base import (
    AbstractClient,
    AbstractCollection,
    Document,
    Filter,
    SearchResult,
    Vector,
)
from vd.util import register_backend

# --------------------------------------------------------------------------- #
# Module-level constants (no magic numbers)
# --------------------------------------------------------------------------- #

#: vd metric -> ES dense_vector similarity value.
_ES_SIMILARITY = {
    "cosine": "cosine",
    "l2": "l2_norm",
    "dot": "dot_product",
}

#: ES dense_vector similarity -> vd metric (the inverse of ``_ES_SIMILARITY``).
_VD_METRIC = {v: k for k, v in _ES_SIMILARITY.items()}

#: Key under the index mapping's ``_meta`` where vd records the collection metric,
#: for a collection whose ``dense_vector`` field is not mapped yet.
_META_METRIC_KEY = "vd_metric"

#: Minimum num_candidates for kNN search — ES requires a sensible floor.
_MIN_NUM_CANDIDATES = 100

#: Most hits (``index.max_result_window``) and kNN candidates of one ES query.
_MAX_RESULTS = 10_000


def _num_candidates(k: int) -> int:
    """How many candidates ES examines per shard to return ``k`` neighbours."""
    return max(k, min(max(k * 2, _MIN_NUM_CANDIDATES), _MAX_RESULTS))


#: Page size used when scrolling all document ids from an index.
_KEYS_PAGE_SIZE = 1_000

#: Default ES URL used when no url/hosts argument is given.
_DEFAULT_URL = "http://localhost:9200"


# --------------------------------------------------------------------------- #
# Helper — index mapping
# --------------------------------------------------------------------------- #


def _build_mapping(dimension: int, metric: str) -> dict:
    """
    Return the Elasticsearch index mapping for a ``vd`` collection.

    Parameters
    ----------
    dimension : int
        Vector dimension (must be known before the index is created).
    metric : str
        Distance metric: ``"cosine"``, ``"dot"``, or ``"l2"``.

    Returns
    -------
    dict
        A ``mappings`` dict suitable for ``es.indices.create(mappings=...)``.
    """
    similarity = _ES_SIMILARITY.get(metric, "cosine")
    return {
        "properties": {
            "embedding": {
                "type": "dense_vector",
                "dims": dimension,
                "index": True,
                "similarity": similarity,
            },
            "text": {"type": "text"},
            "metadata": {"type": "object", "enabled": False},
        }
    }


def _recorded_metric(es: Any, name: str) -> Optional[str]:
    """The vd metric of index ``name``, read from its mapping.

    The metric lives in the ``embedding`` field's ``similarity``, or, while that
    field is not mapped yet (a collection created without ``dimension``), in the
    ``_meta`` vd put on the index. A second client or process reads it here
    instead of assuming cosine (i2mint/vd#33). ``None`` when the mapping records
    none (an index made outside vd).
    """
    return _metric_of_mapping(es.indices.get_mapping(index=name))


def _metric_of_mapping(response: dict) -> Optional[str]:
    """The vd metric recorded in a ``get_mapping`` response (sync or async client)."""
    # keyed by the concrete index, which differs from ``name`` for an alias
    (entry,) = response.values()
    mapping = entry["mappings"]
    similarity = mapping.get("properties", {}).get("embedding", {}).get("similarity")
    if similarity in _VD_METRIC:
        return _VD_METRIC[similarity]
    recorded = mapping.get("_meta", {}).get(_META_METRIC_KEY)
    return recorded if recorded in _ES_SIMILARITY else None


def _collection_mappings(dimension: Optional[int], metric: str) -> dict:
    """The mappings a new collection's index is created with (sync and async).

    The metric goes in ``_meta`` so it is readable before the ``dense_vector``
    field exists; that field is mapped now only when the dimension is known.
    """
    mappings: dict[str, Any] = {
        "_meta": {_META_METRIC_KEY: metric},
        "properties": {
            "text": {"type": "text"},
            "metadata": {"type": "object", "enabled": False},
        },
    }
    if dimension is not None:
        mappings["properties"]["embedding"] = _build_mapping(dimension, metric)[
            "properties"
        ]["embedding"]
    return mappings


def _hit_to_result(hit: dict) -> SearchResult:
    """
    Convert one Elasticsearch kNN hit to a ``vd`` :data:`SearchResult` dict.

    ES kNN ``_score`` is higher-is-better for all three similarity functions
    (cosine, dot_product, l2_norm), so it is used directly as ``score``.

    Parameters
    ----------
    hit : dict
        One element from ``es.search(...)[\"hits\"][\"hits\"]``.

    Returns
    -------
    dict
        ``{"id", "text", "score", "metadata"}``.
    """
    source = hit.get("_source") or {}
    return {
        "id": hit["_id"],
        "text": source.get("text", ""),
        "score": hit["_score"],
        "metadata": source.get("metadata") or {},
    }


def _index_exists(es: Elasticsearch, index: str) -> bool:
    """Return ``True`` if *index* exists in Elasticsearch."""
    return bool(es.indices.exists(index=index))


def _already_exists(exc: BaseException) -> bool:
    """Is *exc* Elasticsearch's "index already exists" refusal?

    Checking for an index and then creating it is two calls, so a concurrent
    creator can win in between; its refusal means the index is there.

    >>> class E(Exception): error = "resource_already_exists_exception"
    >>> _already_exists(E()), _already_exists(ValueError("x"))
    (True, False)
    """
    marker = "resource_already_exists_exception"
    return getattr(exc, "error", None) == marker or marker in str(exc)


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #


class ElasticsearchCollection(AbstractCollection):
    """
    A ``vd`` collection backed by one Elasticsearch index.

    Index creation is deferred until the first write so that ``dimension`` can
    be inferred from the first vector when none is supplied up front. Metadata
    filtering is performed client-side: ``vd`` over-fetches kNN candidates and
    then applies the canonical filter evaluator locally.

    Parameters
    ----------
    name : str
        ES index name. **Must be lowercase** — ES rejects uppercase names.
    es : Elasticsearch
        A live ``elasticsearch.Elasticsearch`` client shared with the owning
        :class:`ElasticsearchClient`.
    embedder : callable, optional
        ``text -> vector`` convenience embedder.
    dimension : int, optional
        Vector dimension. May be deferred until the first write.
    metric : str
        Distance metric: ``"cosine"``, ``"dot"``, or ``"l2"``.
    """

    def __init__(
        self,
        name: str,
        es: Elasticsearch,
        *,
        embedder: Optional[Callable[[str], Vector]] = None,
        dimension: Optional[int] = None,
        metric: str = "cosine",
    ):
        self.name = name
        self._es = es
        self._embedder = embedder
        self.dimension = dimension
        self.metric = metric

    @property
    def native(self) -> Elasticsearch:
        """The raw ``Elasticsearch`` client (escape hatch)."""
        return self._es

    # ----- internal helpers ------------------------------------------------- #

    def _ensure_index(self) -> None:
        """
        Ensure the ``embedding`` dense_vector field is mapped before a write.

        The index itself is created eagerly by
        :meth:`ElasticsearchClient.create_collection`, so an empty collection
        is still visible to ``list_collections`` / ``in`` / ``get_collection``.
        The ``dense_vector`` field, however, needs the vector dimension — not
        known until the first vector arrives — so it is added here, lazily, via
        ``put_mapping``. ``self.dimension`` is guaranteed set by then because
        :meth:`~vd.base.AbstractCollection._vet_vector` runs before ``_write``.
        """
        full_mapping = _build_mapping(self.dimension, self.metric)
        if not _index_exists(self._es, self.name):
            # Index missing (collection created outside the adapter, or the
            # index was dropped) — create it whole.
            try:
                self._es.indices.create(index=self.name, mappings=full_mapping)
                return
            except Exception as e:  # a concurrent writer created it first
                if not _already_exists(e):
                    raise
        mapping = self._es.indices.get_mapping(index=self.name)
        properties = mapping[self.name]["mappings"].get("properties", {})
        if "embedding" not in properties:
            self._es.indices.put_mapping(
                index=self.name,
                properties={"embedding": full_mapping["properties"]["embedding"]},
            )

    # ----- raw primitives --------------------------------------------------- #

    def _write(self, doc: Document) -> None:
        """Upsert one document and refresh the index so it is immediately searchable."""
        self._ensure_index()
        self._es.index(
            index=self.name,
            id=doc.id,
            document={
                "embedding": doc.vector,
                "text": doc.text,
                "metadata": doc.metadata or {},
            },
        )
        self._es.indices.refresh(index=self.name)

    def _write_many(self, docs: list[Document]) -> None:
        """
        Upsert a batch of documents with a single refresh at the end.

        More efficient than calling ``_write`` in a loop when inserting many
        documents, because the expensive ``refresh`` is issued only once.
        """
        self._ensure_index()
        for doc in docs:
            self._es.index(
                index=self.name,
                id=doc.id,
                document={
                    "embedding": doc.vector,
                    "text": doc.text,
                    "metadata": doc.metadata or {},
                },
            )
        # One refresh after the batch — documents become searchable together.
        self._es.indices.refresh(index=self.name)

    def _read(self, key: str) -> Document:
        """
        Fetch one document by id; raise ``KeyError`` if absent or index missing.
        """
        if not _index_exists(self._es, self.name):
            raise KeyError(key)
        try:
            hit = self._es.get(index=self.name, id=key)
        except NotFoundError:
            raise KeyError(key)
        source = hit["_source"]
        return Document(
            id=key,
            text=source.get("text", ""),
            vector=source.get("embedding"),
            metadata=source.get("metadata") or {},
        )

    def _drop(self, key: str) -> None:
        """Delete one document; raise ``KeyError`` if absent or index missing."""
        if not _index_exists(self._es, self.name):
            raise KeyError(key)
        try:
            self._es.delete(index=self.name, id=key)
        except NotFoundError:
            raise KeyError(key)
        self._es.indices.refresh(index=self.name)

    def _keys(self) -> Iterator[str]:
        """
        Iterate all document ids in the index.

        Uses the scroll-based ``helpers.scan`` to walk every document.
        Elasticsearch disallows sorting (fielddata access) on the ``_id``
        field, which rules out an ``_id``-keyed ``search_after`` pagination;
        ``scan`` needs no sort. Ids are materialised into a list (as the
        previous ``search_after`` implementation also did).
        """
        if not _index_exists(self._es, self.name):
            return iter(())
        from elasticsearch.helpers import scan

        ids = [
            hit["_id"]
            for hit in scan(
                self._es,
                index=self.name,
                query={"query": {"match_all": {}}},
                _source=False,
                size=_KEYS_PAGE_SIZE,
            )
        ]
        return iter(ids)

    def _count(self) -> int:
        """Return the number of documents; 0 if the index does not exist yet."""
        if not _index_exists(self._es, self.name):
            return 0
        return int(self._es.count(index=self.name)["count"])

    def _query(
        self,
        vector: Vector,
        *,
        limit: int,
        filter: Optional[Filter],
        **kwargs,
    ) -> Iterable[SearchResult]:
        """
        Run kNN vector search and apply client-side metadata filtering.

        ``num_candidates`` is set to ``max(2 * k, _MIN_NUM_CANDIDATES)`` as
        recommended by the ES docs to balance recall against latency. A
        ``filter`` is applied client-side by
        :func:`~vd.backends._helpers.filtered_search`, which grows ``k`` until
        the page is full.

        Parameters
        ----------
        vector : list[float]
            Query vector (already vetted by the base class).
        limit : int
            Maximum results to return after filtering.
        filter : dict, optional
            Canonical ``vd`` metadata filter.
        **kwargs
            Passed through to ``es.search`` for advanced ES options.
        """
        if not _index_exists(self._es, self.name):
            return []

        def candidates(k):
            response = self._es.search(
                index=self.name,
                knn={
                    "field": "embedding",
                    "query_vector": vector,
                    "k": k,
                    "num_candidates": _num_candidates(k),
                },
                **{"size": k, **kwargs},  # by default only ten hits come back
            )

            hits = response["hits"]["hits"]
            return [_hit_to_result(h) for h in hits]

        return filtered_search(candidates, filter, limit=limit, most=_MAX_RESULTS)

    # ----- native hybrid via ES BM25 + dense, fused client-side ----------- #

    def _lexical_query(
        self,
        text: str,
        *,
        limit: int,
        filter: Optional[Filter],
        **kwargs,
    ) -> list[SearchResult]:
        """
        BM25 lexical search over the ES ``text`` field.

        Used as the lexical side of :meth:`hybrid_search`. Metadata is filtered
        client-side (same approach as :meth:`_query`).
        """
        del kwargs
        if not _index_exists(self._es, self.name):
            return []

        def candidates(k):
            response = self._es.search(
                index=self.name,
                query={"match": {"text": text}},
                size=k,
            )
            hits = response["hits"]["hits"]
            return [_hit_to_result(h) for h in hits]

        return filtered_search(candidates, filter, limit=limit, most=_MAX_RESULTS)

    def hybrid_search(
        self,
        query,
        *,
        query_text=None,
        limit: int = 10,
        filter: Optional[Filter] = None,
        k_dense: Optional[int] = None,
        k_lexical: Optional[int] = None,
        rrf_k: int = 60,
        egress=None,
        **kwargs,
    ):
        """
        Hybrid (kNN + BM25) search via Elasticsearch, fused client-side with RRF.

        See :class:`vd.SupportsHybrid` for the canonical contract. Backend
        notes: ES 8.x has a server-side RRF retriever, but we deliberately run
        ``knn`` and ``match`` separately and fuse client-side so the fused
        score is uniform across vd backends. Pass ``query_text=...``
        explicitly when ``query`` is a vector.
        """
        return self._hybrid_via_rrf(
            query,
            self._lexical_query,
            query_text=query_text,
            limit=limit,
            filter=filter,
            k_dense=k_dense,
            k_lexical=k_lexical,
            rrf_k=rrf_k,
            egress=egress,
            **kwargs,
        )


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


@register_backend("elasticsearch")
class ElasticsearchClient(AbstractClient):
    """
    Elasticsearch client.

    Connects to a running Elasticsearch 8.x instance and exposes its indices
    as ``vd`` collections.

    Parameters
    ----------
    embedder : callable, optional
        Optional ``text -> vector`` convenience embedder.
    url : str
        URL of the Elasticsearch node. Defaults to ``"http://localhost:9200"``.
        Ignored if ``hosts`` is given explicitly.
    hosts : list, optional
        Raw ``hosts`` argument forwarded to the ``Elasticsearch`` constructor
        (useful for multi-node clusters or advanced URL formats). When
        provided, ``url`` is ignored.
    api_key : str or tuple, optional
        API key for Elastic Cloud or a secured self-hosted cluster. Accepts
        the string form (``"id:api_key"``) or a ``(id, api_key)`` tuple, as
        per the ``elasticsearch-py`` 8.x docs. Omit for unauthenticated local
        instances.
    **config
        Additional keyword arguments forwarded to
        ``AbstractClient.__init__`` and stored on ``self.config``.

    Examples
    --------
    Local dev (no auth)::

        from vd.backends.elasticsearch import ElasticsearchClient
        client = ElasticsearchClient()

    Elastic Cloud with an API key::

        client = ElasticsearchClient(
            url="https://my-deployment.es.us-east-1.aws.elastic-cloud.com",
            api_key="my_api_key_string",
        )
    """

    def __init__(
        self,
        *,
        embedder: Optional[Callable[[str], Vector]] = None,
        url: str = _DEFAULT_URL,
        hosts: Optional[list] = None,
        api_key: Optional[Any] = None,
        **config,
    ):
        super().__init__(embedder=embedder, **config)
        es_kwargs: dict[str, Any] = {}
        if api_key is not None:
            es_kwargs["api_key"] = api_key
        self._client = Elasticsearch(hosts if hosts is not None else url, **es_kwargs)

    # ----- AbstractClient interface ----------------------------------------- #

    def create_collection(
        self,
        name: str,
        *,
        dimension: Optional[int] = None,
        metric: str = "cosine",
        **index_config,
    ) -> ElasticsearchCollection:
        """
        Create a new collection (Elasticsearch index).

        The index is created **eagerly** so the collection is immediately
        visible to :meth:`list_collections`, ``in``, and :meth:`get_collection`
        even before its first write. The ``embedding`` ``dense_vector`` field
        is added with a full mapping now when ``dimension`` is supplied, or
        **lazily** on the first write otherwise (Elasticsearch needs the vector
        dimension to map a ``dense_vector`` field).

        Parameters
        ----------
        name : str
            Index name. **Must be lowercase** — Elasticsearch rejects names
            with uppercase letters.
        dimension : int, optional
            Vector dimension. When given, the ``dense_vector`` field is mapped
            now; otherwise it is deferred until the first write.
        metric : str
            Distance metric: ``"cosine"``, ``"dot"``, or ``"l2"``.
        **index_config
            Additional ES index settings (e.g. ``number_of_shards``) forwarded
            to ``es.indices.create(settings=...)``.

        Raises
        ------
        ValueError
            If a collection (index) named ``name`` already exists.
        """
        if _index_exists(self._client, name):
            raise ValueError(f"Collection {name!r} already exists")
        col = ElasticsearchCollection(
            name,
            self._client,
            embedder=self._embedder,
            dimension=dimension,
            metric=metric,
        )
        # Always create the index now (an empty collection must still be
        # listable). The dense_vector field needs the dimension, so it is only
        # mapped here when known — otherwise _ensure_index adds it on first write.
        create_kwargs: dict[str, Any] = {
            "index": name,
            "mappings": _collection_mappings(dimension, metric),
        }
        if index_config:
            create_kwargs["settings"] = index_config
        try:
            self._client.indices.create(**create_kwargs)
        except Exception as e:  # created concurrently since the check above
            if _already_exists(e):
                raise ValueError(f"Collection {name!r} already exists") from e
            raise
        return col

    def get_collection(self, name: str) -> ElasticsearchCollection:
        """
        Return an existing collection.

        Raises
        ------
        KeyError
            If no index named ``name`` exists.
        """
        if not _index_exists(self._client, name):
            raise KeyError(f"Collection {name!r} does not exist")
        return ElasticsearchCollection(
            name,
            self._client,
            embedder=self._embedder,
            metric=_recorded_metric(self._client, name) or "cosine",
        )

    def delete_collection(self, name: str) -> None:
        """
        Drop a collection (delete the Elasticsearch index and all its data).

        Raises
        ------
        KeyError
            If no index named ``name`` exists.
        """
        if not _index_exists(self._client, name):
            raise KeyError(f"Collection {name!r} does not exist")
        try:
            self._client.indices.delete(index=name)
        except NotFoundError:
            raise KeyError(f"Collection {name!r} does not exist")

    def list_collections(self) -> Iterator[str]:
        """
        Iterate the names of all user-managed collections.

        System indices (names starting with ``.``) are excluded because they
        are internal to Elasticsearch and not managed by ``vd``.
        """
        all_indices: dict = self._client.indices.get(index="*")
        return iter(sorted(name for name in all_indices if not name.startswith(".")))

    @property
    def native(self) -> Elasticsearch:
        """The raw ``Elasticsearch`` client (escape hatch)."""
        return self._client

    def close(self) -> None:
        """Close the underlying Elasticsearch transport."""
        self._client.close()


# --------------------------------------------------------------------------- #
# Native async — elasticsearch.AsyncElasticsearch
# --------------------------------------------------------------------------- #

from vd.asynchronous import (  # noqa: E402
    AsyncAbstractClient,
    AsyncAbstractCollection,
    register_async_backend,
)


class NativeAsyncElasticsearchCollection(AsyncAbstractCollection):
    """
    An Elasticsearch index driven by ``AsyncElasticsearch`` — non-blocking I/O.

    Same mapping, kNN query, client-side filtering and scores as
    :class:`ElasticsearchCollection`, so either reads the other's data.
    """

    def __init__(
        self,
        name: str,
        es,
        *,
        embedder: Optional[Callable[[str], Vector]] = None,
        dimension: Optional[int] = None,
        metric: str = "cosine",
    ):
        self.name = name
        self._es = es
        self._embedder = embedder
        self.dimension = dimension
        self.metric = metric

    @property
    def native(self):
        """The raw ``AsyncElasticsearch`` client (escape hatch)."""
        return self._es

    async def _exists(self) -> bool:
        return bool(await self._es.indices.exists(index=self.name))

    async def _ensure_index(self) -> None:
        full_mapping = _build_mapping(self.dimension, self.metric)
        if not await self._exists():
            try:
                await self._es.indices.create(index=self.name, mappings=full_mapping)
                return
            except Exception as e:  # a concurrent writer created it first
                if not _already_exists(e):
                    raise
        mapping = await self._es.indices.get_mapping(index=self.name)
        properties = mapping[self.name]["mappings"].get("properties", {})
        if "embedding" not in properties:
            await self._es.indices.put_mapping(
                index=self.name,
                properties={"embedding": full_mapping["properties"]["embedding"]},
            )

    async def _write_many(self, docs: list[Document]) -> None:
        await self._ensure_index()
        for doc in docs:
            await self._es.index(
                index=self.name,
                id=doc.id,
                document={
                    "embedding": doc.vector,
                    "text": doc.text,
                    "metadata": doc.metadata or {},
                },
            )
        await self._es.indices.refresh(index=self.name)

    async def _read(self, key: str) -> Document:
        if not await self._exists():
            raise KeyError(key)
        try:
            hit = await self._es.get(index=self.name, id=key)
        except NotFoundError:
            raise KeyError(key)
        source = hit["_source"]
        return Document(
            id=key,
            text=source.get("text", ""),
            vector=source.get("embedding"),
            metadata=source.get("metadata") or {},
        )

    async def _drop(self, key: str) -> None:
        if not await self._exists():
            raise KeyError(key)
        try:
            await self._es.delete(index=self.name, id=key)
        except NotFoundError:
            raise KeyError(key)
        await self._es.indices.refresh(index=self.name)

    async def _keys(self):
        if not await self._exists():
            return
        from elasticsearch.helpers import async_scan

        async for hit in async_scan(
            self._es,
            index=self.name,
            query={"query": {"match_all": {}}},
            _source=False,
            size=_KEYS_PAGE_SIZE,
        ):
            yield hit["_id"]

    async def _count(self) -> int:
        if not await self._exists():
            return 0
        return int((await self._es.count(index=self.name))["count"])

    async def _query(
        self,
        vector: Vector,
        *,
        limit: int,
        filter: Optional[Filter],
        **kwargs,
    ) -> list[SearchResult]:
        if not await self._exists():
            return []

        async def candidates(k):
            response = await self._es.search(
                index=self.name,
                knn={
                    "field": "embedding",
                    "query_vector": vector,
                    "k": k,
                    "num_candidates": _num_candidates(k),
                },
                **{"size": k, **kwargs},  # by default only ten hits come back
            )
            return [_hit_to_result(h) for h in response["hits"]["hits"]]

        return await filtered_search_async(
            candidates, filter, limit=limit, most=_MAX_RESULTS
        )


class NativeAsyncElasticsearchClient(AsyncAbstractClient):
    """
    Native async Elasticsearch client — what ``await vd.connect_async(
    "elasticsearch", ...)`` returns. Same arguments as :class:`ElasticsearchClient`
    (``url`` or ``hosts``, ``api_key``). Needs ``aiohttp`` (the async transport).
    """

    backend_name = "elasticsearch"

    def __init__(
        self,
        *,
        embedder: Optional[Callable[[str], Vector]] = None,
        url: str = _DEFAULT_URL,
        hosts: Optional[list] = None,
        api_key: Optional[Any] = None,
        **config,
    ):
        from elasticsearch import AsyncElasticsearch

        super().__init__(embedder=embedder, **config)
        es_kwargs: dict[str, Any] = {}
        if api_key is not None:
            es_kwargs["api_key"] = api_key
        self._client = AsyncElasticsearch(
            hosts if hosts is not None else url, **es_kwargs
        )

    def _collection(self, name, *, dimension, metric):
        return NativeAsyncElasticsearchCollection(
            name,
            self._client,
            embedder=self._embedder,
            dimension=dimension,
            metric=metric,
        )

    async def _exists(self, name: str) -> bool:
        return bool(await self._client.indices.exists(index=name))

    async def create_collection(
        self,
        name: str,
        *,
        dimension: Optional[int] = None,
        metric: str = "cosine",
        **index_config,
    ) -> NativeAsyncElasticsearchCollection:
        if await self._exists(name):
            raise ValueError(f"Collection {name!r} already exists")
        create_kwargs: dict[str, Any] = {
            "index": name,
            "mappings": _collection_mappings(dimension, metric),
        }
        if index_config:
            create_kwargs["settings"] = index_config
        try:
            await self._client.indices.create(**create_kwargs)
        except Exception as e:  # created concurrently since the check above
            if _already_exists(e):
                raise ValueError(f"Collection {name!r} already exists") from e
            raise
        return self._collection(name, dimension=dimension, metric=metric)

    async def get_collection(self, name: str) -> NativeAsyncElasticsearchCollection:
        if not await self._exists(name):
            raise KeyError(f"Collection {name!r} does not exist")
        mapping = await self._client.indices.get_mapping(index=name)
        return self._collection(
            name, dimension=None, metric=_metric_of_mapping(mapping) or "cosine"
        )

    async def delete_collection(self, name: str) -> None:
        if not await self._exists(name):
            raise KeyError(f"Collection {name!r} does not exist")
        try:
            await self._client.indices.delete(index=name)
        except NotFoundError:
            raise KeyError(f"Collection {name!r} does not exist")

    async def list_collections(self):
        all_indices = await self._client.indices.get(index="*")
        for name in sorted(n for n in all_indices if not n.startswith(".")):
            yield name

    async def close(self) -> None:
        await self._client.close()


register_async_backend("elasticsearch")(NativeAsyncElasticsearchClient)
