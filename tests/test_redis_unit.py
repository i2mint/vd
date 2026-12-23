"""Server-free unit tests for the redis backend (fake ``redis`` clients).

The RediSearch index is created lazily on first write, as check-then-create.
Two first writers to a fresh collection can both see no index; the one that
loses the creation race gets ``Index already exists``, which must not cost it
its document (#69).
"""

import asyncio

import pytest

pytest.importorskip("numpy")
pytest.importorskip("redis")

from redis.exceptions import ResponseError  # noqa: E402

import vd  # noqa: E402
from vd.backends.redis import (  # noqa: E402
    NativeAsyncRedisCollection,
    RedisCollection,
)


class _AsyncFT:
    """``FT.INFO`` and ``FT.CREATE`` each take one network round trip."""

    def __init__(self, server, name):
        self.server, self.name = server, name

    async def info(self):
        await asyncio.sleep(0)
        if self.name not in self.server.indexes:
            raise ResponseError("Unknown index name")
        return {"num_docs": 0}

    async def create_index(self, schema, definition=None):
        await asyncio.sleep(0)
        if self.name in self.server.indexes:
            raise ResponseError("Index already exists")
        self.server.indexes.add(self.name)


class _AsyncPipeline:
    def __init__(self, server):
        self.server, self.ops = server, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    def hset(self, key, mapping):
        self.ops.append((key, mapping))

    async def execute(self):
        for key, mapping in self.ops:
            self.server.data[key] = mapping


class _FakeAsyncRedis:
    def __init__(self):
        self.indexes, self.data = set(), {}

    def ft(self, name):
        return _AsyncFT(self, name)

    def pipeline(self, transaction=False):
        return _AsyncPipeline(self)


def _doc(i, vector):
    return vd.Document(id=i, text=i, vector=vector)


@pytest.mark.asyncio
async def test_async_concurrent_first_writes_both_land():
    server = _FakeAsyncRedis()
    col = NativeAsyncRedisCollection("fresh", server, dimension=2)
    results = await asyncio.gather(
        col.set("a", _doc("a", [1.0, 0.0])),
        col.set("b", _doc("b", [0.0, 1.0])),
        return_exceptions=True,
    )
    assert results == [None, None]
    assert len(server.data) == 2


class _RacedSyncFT:
    """Another writer creates the index between our ``FT.INFO`` and ``FT.CREATE``."""

    def __init__(self, server, name):
        self.server, self.name = server, name

    def info(self):
        raise ResponseError("Unknown index name")

    def create_index(self, schema, definition=None):
        raise ResponseError(self.server.create_error)


class _FakeSyncRedis:
    def __init__(self, create_error="Index already exists"):
        self.create_error, self.data = create_error, {}

    def ft(self, name):
        return _RacedSyncFT(self, name)

    def hset(self, key, mapping):
        self.data[key] = mapping


def test_sync_write_survives_losing_the_index_creation_race():
    server = _FakeSyncRedis()
    col = RedisCollection("fresh", server, dimension=2)
    col["a"] = _doc("a", [1.0, 0.0])
    assert len(server.data) == 1


def test_sync_other_index_creation_errors_still_raise():
    server = _FakeSyncRedis(create_error="Invalid field type for field `embedding`")
    col = RedisCollection("fresh", server, dimension=2)
    with pytest.raises(ResponseError, match="Invalid field type"):
        col["a"] = _doc("a", [1.0, 0.0])
    assert server.data == {}


class _KnnFT:
    """An index of 50 rows: like RediSearch, ten unless the query asks for more."""

    def __init__(self, server, name):
        self.server = server

    def info(self):
        return {"num_docs": 50}

    def search(self, query, query_params=None):
        from types import SimpleNamespace

        self.server.query = query
        args = [str(a) for a in query.get_args()]
        offset, num = 0, 10
        if "LIMIT" in args:
            at = args.index("LIMIT")
            offset, num = int(args[at + 1]), int(args[at + 2])
        if num > 1_000_000:
            raise RuntimeError("LIMIT exceeds maximum of 1000000")
        rows = range(50)[offset : offset + num]
        return SimpleNamespace(
            docs=[
                SimpleNamespace(
                    vd_id=str(i), text=str(i), metadata='{"i": %d}' % i, vd_score="0.1"
                )
                for i in rows
            ]
        )


class _AsyncKnnFT(_KnnFT):
    async def info(self):
        return super().info()

    async def search(self, query, query_params=None):
        return super().search(query, query_params)


class _KnnRedis:
    def __init__(self, ft):
        self._ft = ft

    def ft(self, name):
        return self._ft(self, name)


@pytest.mark.parametrize("limit", [3, 10, 20])
def test_search_asks_for_as_many_rows_as_wanted(limit):
    col = RedisCollection("docs", _KnnRedis(_KnnFT), dimension=2)
    assert len(list(col.search([1.0, 0.0], limit=limit))) == limit


def test_a_limit_over_what_redis_allows_reads_all_it_can():
    col = RedisCollection("docs", _KnnRedis(_KnnFT), dimension=2)
    assert len(list(col.search([1.0, 0.0], limit=2_000_000))) == 50
    assert len(col._lexical_query("word", limit=2_000_000, filter=None)) == 50


def test_a_filtered_search_reads_beyond_the_first_ten_rows():
    col = RedisCollection("docs", _KnnRedis(_KnnFT), dimension=2)
    hits = list(col.search([1.0, 0.0], limit=5, filter={"i": {"$gte": 10}}))
    assert [h["id"] for h in hits] == ["10", "11", "12", "13", "14"]


@pytest.mark.asyncio
async def test_async_search_asks_for_as_many_rows_as_wanted():
    col = NativeAsyncRedisCollection("docs", _KnnRedis(_AsyncKnnFT), dimension=2)
    hits = col.search([1.0, 0.0], limit=20)
    if hasattr(hits, "__await__"):
        hits = await hits
    hits = [h async for h in hits] if hasattr(hits, "__aiter__") else list(hits)
    assert len(hits) == 20
