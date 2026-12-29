"""
LanceDB backend.

LanceDB is an embedded, multimodal vector database on the Lance columnar
format — embedded like Chroma, but with cheap schema evolution, versioning,
and a storage layout that is portable (copy the ``.lance`` directory) and
S3-native. Each ``vd`` collection is one Lance table with columns
``(id, text, vector, metadata)``; metadata travels as a JSON string and the
canonical filter is applied client-side (over-fetching candidates first).

Collections satisfy :class:`vd.SupportsHybrid`: the lexical side runs on
LanceDB's built-in BM25 full-text index over ``text`` (no extra package),
created on the first :meth:`~LanceDBCollection.hybrid_search` call.

``await vd.connect_async("lancedb", path=...)`` returns the **native** async
client (:class:`NativeAsyncLanceDBClient`, over ``lancedb.connect_async``):
real non-blocking I/O, same table layout, so either client reads what the
other wrote. Its hybrid search uses the same native full-text index as the sync
collection (async dense + LanceDB BM25, fused with RRF).

Requires: ``pip install lancedb``
"""

from __future__ import annotations

import asyncio
import inspect
import json
import tempfile
import threading
import weakref
from typing import AsyncIterator, Callable, Iterable, Iterator, Optional

try:
    import lancedb
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "The lancedb backend needs the 'lancedb' package. "
        "Install it with: pip install lancedb"
    ) from e

from vd.asynchronous import (
    AsyncAbstractClient,
    AsyncAbstractCollection,
    register_async_backend,
)
from vd.backends._helpers import (
    filtered_search,
    filtered_search_async,
    score_from_distance,
)
from vd.base import (
    AbstractClient,
    AbstractCollection,
    Document,
    Filter,
    SearchResult,
    Vector,
)
from vd.util import register_backend

#: Serializes FTS-index creation within the process (see ``_ensure_fts_index``).
_FTS_INDEX_LOCK = threading.Lock()

#: The async twin of ``_FTS_INDEX_LOCK``: one :class:`asyncio.Lock` per event loop and
#: ``(database uri, table name)``, so concurrent first uses build the index once.
_ASYNC_FTS_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict]" = (
    weakref.WeakKeyDictionary()
)

#: ``(database uri, table name)`` pairs known to have the FTS index on ``text``.
#: Shared by every collection object; entries are dropped when the table is.
_FTS_READY: set = set()

#: vd metric -> LanceDB distance-type name.
_METRIC = {"cosine": "cosine", "l2": "l2", "dot": "dot"}

#: Schema-metadata key recording the collection's vd metric. Lance tables do
#: not record a query metric, so vd writes its own when it creates the table,
#: and any client opening the table later reads it back (i2mint/vd#31).
_METRIC_KEY = b"vd:metric"

#: The metric assumed for a table that records none: one written by a vd
#: release before i2mint/vd#31 (whose default metric was cosine) or by another
#: tool. Pass ``metric=`` to ``LanceDBCollection`` when you know better.
_UNRECORDED_METRIC = "cosine"


def _recorded_metric(table) -> Optional[str]:
    """The vd metric a Lance table records in its schema metadata, if any."""
    metadata = getattr(table.schema, "metadata", None) or {}
    value = metadata.get(_METRIC_KEY)
    return value.decode() if isinstance(value, bytes) else value


def _rows_with_metric(rows: list[dict], metric: str):
    """``rows`` as an Arrow table whose schema records ``metric``."""
    import pyarrow as pa

    dimension = len(rows[0]["vector"])
    schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dimension)),
            pa.field("metadata", pa.string()),
        ],
        metadata={_METRIC_KEY: metric.encode()},
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _sql_str(value: str) -> str:
    """Quote a string for a LanceDB SQL ``where`` predicate."""
    return "'" + value.replace("'", "''") + "'"


def _hits_to_results(hits: list[dict], metric: str) -> list:
    """Dense hits (rows with ``_distance``) as vd search results."""
    results = []
    for hit in hits:
        doc = LanceDBCollection._to_document(hit)
        results.append(
            {
                "id": doc.id,
                "text": doc.text,
                "score": score_from_distance(hit.get("_distance", 0.0), metric),
                "metadata": doc.metadata,
            }
        )
    return results


def _table_names(db) -> list[str]:
    """Return the table names of a LanceDB connection, across client versions."""
    listed = db.list_tables() if hasattr(db, "list_tables") else db.table_names()
    # Newer clients return a response object with a ``.tables`` attribute.
    return list(getattr(listed, "tables", listed))


class LanceDBCollection(AbstractCollection):
    """A collection backed by one Lance table."""

    def __init__(
        self,
        name: str,
        db,
        *,
        embedder: Optional[Callable[[str], Vector]] = None,
        dimension: Optional[int] = None,
        metric: str = "cosine",
    ):
        self.name = name
        self._db = db
        self._embedder = embedder
        self.dimension = dimension
        self.metric = metric

    @property
    def _table(self):
        """Open the underlying Lance table, or ``None`` if not created yet."""
        try:
            return self._db.open_table(self.name)
        except Exception:
            return None

    @property
    def native(self):
        """The raw Lance table (escape hatch), or ``None`` before the first write."""
        return self._table

    @staticmethod
    def _row(doc: Document) -> dict:
        return {
            "id": doc.id,
            "text": doc.text,
            "vector": doc.vector,
            "metadata": json.dumps(doc.metadata or {}),
        }

    # ----- raw primitives ------------------------------------------------- #

    def _write(self, doc: Document) -> None:
        self._write_many([doc])

    def _write_many(self, docs: list[Document]) -> None:
        rows = [self._row(d) for d in docs]
        table = self._table
        if table is None:
            self._db.create_table(self.name, data=_rows_with_metric(rows, self.metric))
        else:
            (
                table.merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )

    def _read(self, key: str) -> Document:
        table = self._table
        if table is None:
            raise KeyError(key)
        hits = table.search().where(f"id = {_sql_str(key)}").limit(1).to_list()
        if not hits:
            raise KeyError(key)
        return self._to_document(hits[0])

    def _drop(self, key: str) -> None:
        table = self._table
        if table is None:
            raise KeyError(key)
        if not table.search().where(f"id = {_sql_str(key)}").limit(1).to_list():
            raise KeyError(key)
        table.delete(f"id = {_sql_str(key)}")

    def _keys(self) -> Iterator[str]:
        table = self._table
        if table is None:
            return iter(())
        return iter(table.to_arrow().column("id").to_pylist())

    def _count(self) -> int:
        table = self._table
        return table.count_rows() if table is not None else 0

    def _query(
        self,
        vector: Vector,
        *,
        limit: int,
        filter: Optional[Filter],
        **kwargs,
    ) -> Iterable[SearchResult]:
        table = self._table
        if table is None:
            return []

        def candidates(fetch):
            hits = (
                table.search(vector)
                .metric(_METRIC.get(self.metric, "cosine"))
                .limit(fetch)
                .to_list()
            )
            return _hits_to_results(hits, self.metric)

        return filtered_search(candidates, filter, limit=limit)

    # ----- native hybrid: LanceDB FTS (BM25) + dense, fused with RRF ------ #

    @staticmethod
    def _has_fts_index(table) -> bool:
        """Whether ``table`` has LanceDB's full-text index on ``text``."""
        return any(
            getattr(index, "index_type", None) == "FTS"
            and list(getattr(index, "columns", [])) == ["text"]
            for index in table.list_indices()
        )

    def _fts_key(self) -> tuple:
        return (getattr(self._db, "uri", id(self._db)), self.name)

    def _ensure_fts_index(self, table) -> None:
        """
        Build LanceDB's native full-text index on ``text`` if it is missing.

        Known-indexed tables are cached per ``(database, table)``, so the
        check costs nothing after the first call. Creation is serialized by a
        process-wide lock (taken only when the index is missing), and a
        failed create is tolerated when the index turns out to exist
        afterwards (a concurrent creator in another process).
        """
        key = self._fts_key()
        if key in _FTS_READY:
            return
        if not self._has_fts_index(table):
            with _FTS_INDEX_LOCK:
                table = self._table or table
                if not self._has_fts_index(table):
                    try:
                        if "config" in inspect.signature(table.create_index).parameters:
                            from lancedb.index import FTS

                            table.create_index("text", config=FTS(), replace=False)
                        else:  # pragma: no cover - lancedb before the FTS() config
                            table.create_fts_index(
                                "text", replace=False, use_tantivy=False
                            )
                    except Exception:
                        fresh = self._table
                        if fresh is None or not self._has_fts_index(fresh):
                            raise
        _FTS_READY.add(key)

    def _lexical_query(
        self,
        text: str,
        *,
        limit: int,
        filter: Optional[Filter],
        **kwargs,
    ) -> list[SearchResult]:
        """
        BM25 lexical search through LanceDB's built-in full-text index.

        The lexical side of :meth:`hybrid_search`. The index on ``text`` is
        built on the first call; rows written afterwards are still searched
        (LanceDB scans unindexed rows), so no rebuild is needed for
        correctness. Building the index is a write, so on read-only storage
        create it beforehand (``collection.native.create_index("text",
        config=lancedb.index.FTS())``). Call ``collection.native.optimize()``
        after large ingests to fold new rows into the index for speed. Metadata is
        filtered client-side, as in :meth:`_query`.
        """
        del kwargs

        def candidates(fetch):
            for attempt in range(2):
                table = self._table
                if table is None:
                    return []
                self._ensure_fts_index(table)
                table = self._table  # reopen: a handle from before the index misses it
                if table is None:  # dropped in the meantime
                    return []
                try:
                    hits = table.search(text, query_type="fts").limit(fetch).to_list()
                    break
                except (ValueError, RuntimeError) as error:
                    # The table was dropped and recreated since the index was
                    # cached: forget it and build the index again, once. Decided by
                    # the index being gone, not by the error's text (which differs
                    # across lancedb releases, as does ValueError vs RuntimeError).
                    if attempt or self._has_fts_index(table):
                        raise
                    _FTS_READY.discard(self._fts_key())
            results = []
            for hit in hits:
                doc = self._to_document(hit)
                results.append(
                    {
                        "id": doc.id,
                        "text": doc.text,
                        "score": float(hit.get("_score", 0.0)),
                        "metadata": doc.metadata,
                    }
                )
            return results

        return filtered_search(candidates, filter, limit=limit)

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
        Hybrid (dense + native FTS) search, fused client-side with RRF.

        See :class:`vd.SupportsHybrid` for the canonical contract. The dense
        side is :meth:`_query`; the lexical side is :meth:`_lexical_query`
        (LanceDB's BM25 full-text index, built on first use). Fusion is done
        by ``vd`` rather than LanceDB's own ``query_type="hybrid"`` so the
        fused score is the same RRF score on every backend. Pass
        ``query_text=...`` when ``query`` is a vector.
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

    @staticmethod
    def _to_document(row: dict) -> Document:
        vector = row.get("vector")
        return Document(
            id=row["id"],
            text=row.get("text") or "",
            vector=list(vector) if vector is not None else None,
            metadata=json.loads(row.get("metadata") or "{}"),
        )


@register_backend("lancedb")
class LanceDBClient(AbstractClient):
    """
    LanceDB client.

    Parameters
    ----------
    path : str, optional
        Directory for the Lance database (or an ``s3://`` URI). If omitted, a
        temporary directory is used and the data is not persisted.
    embedder : callable, optional
        Optional ``text -> vector`` convenience embedder.
    """

    def __init__(
        self,
        *,
        embedder: Optional[Callable[[str], Vector]] = None,
        path: Optional[str] = None,
        **config,
    ):
        super().__init__(embedder=embedder, **config)
        self._path = path or tempfile.mkdtemp(prefix="vd_lancedb_")
        self._client = lancedb.connect(self._path)
        self._metrics: dict[str, str] = {}

    def create_collection(
        self,
        name: str,
        *,
        dimension: Optional[int] = None,
        metric: str = "cosine",
        **index_config,
    ) -> LanceDBCollection:
        if name in set(_table_names(self._client)) or name in self._metrics:
            raise ValueError(f"Collection {name!r} already exists")
        self._metrics[name] = metric
        return LanceDBCollection(
            name,
            self._client,
            embedder=self._embedder,
            dimension=dimension,
            metric=metric,
        )

    def get_collection(self, name: str) -> LanceDBCollection:
        # A collection exists either as a created Lance table or as one that
        # was create_collection'd but not yet written to.
        if name in set(_table_names(self._client)):
            # The table is the truth: another client or process may have
            # created it, and this one's memory says nothing about it.
            table = self._client.open_table(name)
            metric = _recorded_metric(table) or _UNRECORDED_METRIC
        elif name in self._metrics:
            metric = self._metrics[name]  # created here, not written yet
        else:
            raise KeyError(f"Collection {name!r} does not exist")
        return LanceDBCollection(
            name, self._client, embedder=self._embedder, metric=metric
        )

    def delete_collection(self, name: str) -> None:
        if name not in set(_table_names(self._client)) and name not in self._metrics:
            raise KeyError(f"Collection {name!r} does not exist")
        if name in set(_table_names(self._client)):
            self._client.drop_table(name)
        self._metrics.pop(name, None)
        _FTS_READY.discard((getattr(self._client, "uri", id(self._client)), name))

    def list_collections(self) -> Iterator[str]:
        names = set(_table_names(self._client)) | set(self._metrics)
        return iter(sorted(names))


# --------------------------------------------------------------------------- #
# Native async (lancedb.connect_async)
# --------------------------------------------------------------------------- #


async def _async_table_names(db) -> list[str]:
    """The table names of an ``AsyncConnection``."""
    return list(getattr(await db.list_tables(), "tables", None) or [])


async def _async_recorded_metric(table) -> Optional[str]:
    metadata = getattr(await table.schema(), "metadata", None) or {}
    value = metadata.get(_METRIC_KEY)
    return value.decode() if isinstance(value, bytes) else value


class NativeAsyncLanceDBCollection(AsyncAbstractCollection):
    """
    A Lance table driven by LanceDB's async API — non-blocking I/O.

    Same columns, metric record, filtering and scores as
    :class:`LanceDBCollection`, so data written by either is readable by both.
    """

    def __init__(
        self,
        name: str,
        db,
        *,
        embedder: Optional[Callable[[str], Vector]] = None,
        dimension: Optional[int] = None,
        metric: str = "cosine",
    ):
        self.name = name
        self._db = db
        self._embedder = embedder
        self.dimension = dimension
        self.metric = metric

    @property
    def native(self):
        """The raw ``AsyncConnection`` (escape hatch; ``await native.open_table(name)``)."""
        return self._db

    async def _table(self):
        """The ``AsyncTable``, or ``None`` before the first write."""
        if self.name not in await _async_table_names(self._db):
            return None
        return await self._db.open_table(self.name)

    async def _find(self, table, key: str) -> list[dict]:
        return await table.query().where(f"id = {_sql_str(key)}").limit(1).to_list()

    # ----- async raw primitives ------------------------------------------ #

    async def _write_many(self, docs: list[Document]) -> None:
        rows = [LanceDBCollection._row(d) for d in docs]
        table = await self._table()
        if table is None:
            await self._db.create_table(
                self.name, data=_rows_with_metric(rows, self.metric)
            )
        else:
            await (
                table.merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )

    async def _read(self, key: str) -> Document:
        table = await self._table()
        hits = await self._find(table, key) if table is not None else []
        if not hits:
            raise KeyError(key)
        return LanceDBCollection._to_document(hits[0])

    async def _drop(self, key: str) -> None:
        table = await self._table()
        if table is None or not await self._find(table, key):
            raise KeyError(key)
        await table.delete(f"id = {_sql_str(key)}")

    async def _keys(self) -> AsyncIterator[str]:
        table = await self._table()
        if table is None:
            return
        for key in (await table.to_arrow()).column("id").to_pylist():
            yield key

    async def _count(self) -> int:
        table = await self._table()
        return await table.count_rows() if table is not None else 0

    async def _query(
        self,
        vector: Vector,
        *,
        limit: int,
        filter: Optional[Filter],
        **kwargs,
    ) -> list[SearchResult]:
        table = await self._table()
        if table is None:
            return []

        async def candidates(fetch):
            hits = await (
                table.vector_search(list(vector))
                .distance_type(_METRIC.get(self.metric, "cosine"))
                .limit(fetch)
                .to_list()
            )
            return _hits_to_results(hits, self.metric)

        return await filtered_search_async(candidates, filter, limit=limit)

    # ----- native hybrid: LanceDB FTS (BM25) + dense, fused with RRF ------ #

    def _fts_key(self) -> tuple:
        return (getattr(self._db, "uri", id(self._db)), self.name)

    @staticmethod
    async def _has_fts_index(table) -> bool:
        return any(
            getattr(index, "index_type", None) == "FTS"
            and list(getattr(index, "columns", [])) == ["text"]
            for index in await table.list_indices()
        )

    async def _ensure_fts_index(self, table) -> None:
        """Build the full-text index on ``text`` if missing (as the sync collection).

        Known-indexed tables share the sync side's per-``(database, table)`` cache.
        Creation is serialized per event loop and ``(database, table)`` by an
        :class:`asyncio.Lock`, so concurrent first uses build it once; a failed create
        is still tolerated when the index turns out to exist afterwards (a creator in
        another process or loop).
        """
        key = self._fts_key()
        if key in _FTS_READY:
            return
        if await self._has_fts_index(table):
            _FTS_READY.add(key)
            return
        locks = _ASYNC_FTS_LOCKS.setdefault(asyncio.get_running_loop(), {})
        async with locks.setdefault(key, asyncio.Lock()):
            if key in _FTS_READY:
                return
            table = await self._table() or table
            if not await self._has_fts_index(table):
                from lancedb.index import FTS

                try:
                    await table.create_index("text", config=FTS(), replace=False)
                except Exception:
                    fresh = await self._table()
                    if fresh is None or not await self._has_fts_index(fresh):
                        raise
            _FTS_READY.add(key)

    async def _lexical_query(
        self, text: str, *, limit: int, filter: Optional[Filter]
    ) -> list[SearchResult]:
        """BM25 lexical search through LanceDB's full-text index (built on first use).

        The async twin of :meth:`LanceDBCollection._lexical_query`: same index, same
        scores, metadata filtered client-side.
        """

        async def candidates(fetch):
            for attempt in range(2):
                table = await self._table()
                if table is None:
                    return []
                await self._ensure_fts_index(table)
                table = (
                    await self._table()
                )  # reopen: a handle from before the index misses it
                if table is None:
                    return []
                try:
                    query = await table.search(text, query_type="fts")
                    hits = await query.limit(fetch).to_list()
                    break
                except (ValueError, RuntimeError) as error:
                    # dropped and recreated since the index was cached: rebuild, once
                    if attempt or await self._has_fts_index(table):
                        raise
                    _FTS_READY.discard(self._fts_key())
            results = []
            for hit in hits:
                doc = LanceDBCollection._to_document(hit)
                results.append(
                    {
                        "id": doc.id,
                        "text": doc.text,
                        "score": float(hit.get("_score", 0.0)),
                        "metadata": doc.metadata,
                    }
                )
            return results

        return await filtered_search_async(candidates, filter, limit=limit)

    async def hybrid_search(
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
    ) -> AsyncIterator[SearchResult]:
        """
        Hybrid (dense + native FTS) search, fused client-side with RRF.

        The async twin of :meth:`LanceDBCollection.hybrid_search`, and what
        :func:`vd.hybrid_search_async` awaits for this collection (instead of its
        O(N) client-side BM25 scan). Backend fusion knobs in ``**kwargs`` are dropped,
        as on the sync side.
        """
        from vd.filters import validate_filter
        from vd.search import _HYBRID_OVERFETCH_FLOOR, _rrf_fuse

        del kwargs
        validate_filter(filter, supported=self.supported_filter_operators)
        if isinstance(
            query, str
        ):  # embed off the loop; the text stays the lexical side
            query_text = query if query_text is None else query_text
            query = await self._embed_off_loop(query)
        vec, text = self._resolve_hybrid_inputs(query, query_text)
        floor = max(4 * limit, _HYBRID_OVERFETCH_FLOOR)
        dense = await self._query(
            vec, limit=k_dense if k_dense is not None else floor, filter=filter
        )
        lexical = await self._lexical_query(
            text, limit=k_lexical if k_lexical is not None else floor, filter=filter
        )
        for hit in _rrf_fuse([dense, lexical], rrf_k=rrf_k, limit=limit):
            yield egress(hit) if egress is not None else hit


class NativeAsyncLanceDBClient(AsyncAbstractClient):
    """
    Native async LanceDB client — what ``await vd.connect_async("lancedb")``
    returns.

    Takes the same arguments as :class:`LanceDBClient` (``path``, ``embedder``).
    Construct it with :meth:`open` (``lancedb.connect_async`` is a coroutine);
    :func:`vd.connect_async` does that for you.

    Examples
    --------
    >>> import asyncio, vd
    >>> async def go():
    ...     async with await vd.connect_async("lancedb") as client:
    ...         col = await client.create_collection("docs", dimension=2)
    ...         await col.set("a", vd.Document(id="a", text="x", vector=[1.0, 0.0]))
    ...         return client.native_async, await col.count()
    >>> asyncio.run(go())
    (True, 1)
    """

    backend_name = "lancedb"

    def __init__(
        self,
        db,
        *,
        path: str,
        embedder: Optional[Callable[[str], Vector]] = None,
        **config,
    ):
        super().__init__(embedder=embedder, **config)
        self._path = path
        self._client = db
        self._metrics: dict[str, str] = {}

    @classmethod
    async def open(
        cls,
        *,
        embedder: Optional[Callable[[str], Vector]] = None,
        path: Optional[str] = None,
        **config,
    ) -> "NativeAsyncLanceDBClient":
        """Connect (a temporary directory when ``path`` is omitted, as the sync client)."""
        path = path or tempfile.mkdtemp(prefix="vd_lancedb_")
        db = await lancedb.connect_async(path)
        return cls(db, path=path, embedder=embedder, **config)

    def _collection(
        self, name: str, *, dimension: Optional[int], metric: str
    ) -> NativeAsyncLanceDBCollection:
        return NativeAsyncLanceDBCollection(
            name,
            self._client,
            embedder=self._embedder,
            dimension=dimension,
            metric=metric,
        )

    async def create_collection(
        self,
        name: str,
        *,
        dimension: Optional[int] = None,
        metric: str = "cosine",
        **index_config,
    ) -> NativeAsyncLanceDBCollection:
        if name in await _async_table_names(self._client) or name in self._metrics:
            raise ValueError(f"Collection {name!r} already exists")
        self._metrics[name] = metric
        return self._collection(name, dimension=dimension, metric=metric)

    async def get_collection(self, name: str) -> NativeAsyncLanceDBCollection:
        if name in await _async_table_names(self._client):
            table = await self._client.open_table(name)
            metric = await _async_recorded_metric(table) or _UNRECORDED_METRIC
        elif name in self._metrics:
            metric = self._metrics[name]
        else:
            raise KeyError(f"Collection {name!r} does not exist")
        return self._collection(name, dimension=None, metric=metric)

    async def delete_collection(self, name: str) -> None:
        exists = name in await _async_table_names(self._client)
        if not exists and name not in self._metrics:
            raise KeyError(f"Collection {name!r} does not exist")
        if exists:
            await self._client.drop_table(name)
        self._metrics.pop(name, None)
        _FTS_READY.discard((getattr(self._client, "uri", self._path), name))

    async def list_collections(self) -> AsyncIterator[str]:
        names = set(await _async_table_names(self._client)) | set(self._metrics)
        for name in sorted(names):
            yield name


register_async_backend("lancedb", NativeAsyncLanceDBClient.open)
