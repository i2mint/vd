"""A filtered search returns a full page wherever its matches rank, on every backend."""

import asyncio
import math
import random
import warnings

import pytest

import vd
from vd.backends import _helpers

N_DOCS = 300
RARE = {"tag": "rare"}


def _docs(rare_ranks, n=N_DOCS):
    """``n`` documents by growing distance to ``[1, 0]``; those at ``rare_ranks`` tagged."""
    for i in range(n):
        angle = i * math.pi / (2 * n)
        tag = "rare" if i in rare_ranks else "common"
        vector = [math.cos(angle), math.sin(angle)]
        yield vd.Document(id=f"d{i}", text="same", vector=vector, metadata={"tag": tag})


def _search_all(docs, filter, *, limit, **kwargs):
    """``(ids, fetches)`` of a filtered search over ``docs``, which are best first."""
    ranked = [{"id": d.id, "metadata": d.metadata} for d in docs]
    fetches = []

    def candidates(n):
        fetches.append(n)
        return ranked[:n]

    async def candidates_async(n):
        return ranked[:n]

    hits = _helpers.filtered_search(candidates, filter, limit=limit, **kwargs)
    assert hits == asyncio.run(
        _helpers.filtered_search_async(candidates_async, filter, limit=limit, **kwargs)
    )
    return [h["id"] for h in hits], fetches


@pytest.mark.parametrize("limit", [1, 2, 7, 30, 400])
@pytest.mark.parametrize("ranks", [(), (0,), (299,), (5, 150, 299), range(0, 300, 7)])
def test_it_finds_what_a_full_scan_finds(ranks, limit):
    docs = list(_docs(set(ranks)))
    everything = [{"id": d.id, "metadata": d.metadata} for d in docs]
    for filter in (RARE, None):
        expected = _helpers.apply_client_filter(everything, filter, limit=limit)
        ids, fetches = _search_all(docs, filter, limit=limit)
        assert ids == [hit["id"] for hit in expected]
        assert fetches == sorted(set(fetches)) and (filter or fetches == [limit])


def test_it_stops_at_the_most_with_a_warning():
    docs = list(_docs({3, 299}))
    with pytest.warns(UserWarning, match="read the 50 nearest .* 1 of the 2 matches"):
        ids, fetches = _search_all(docs, RARE, limit=2, most=50)
    assert (ids, fetches) == (["d3"], [20, 50])


def test_a_full_page_or_a_whole_collection_is_no_reason_to_warn():
    docs = list(_docs({3, 299}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _search_all(docs, RARE, limit=1, most=50)[0] == ["d3"]
        assert _search_all(docs, RARE, limit=5, most=301)[0] == ["d3", "d299"]


def test_a_failure_to_read_on_keeps_what_was_found():
    docs = [{"id": d.id, "metadata": d.metadata} for d in _docs({3, 299})]

    def candidates(n):
        if n > 20:
            raise RuntimeError("too many")
        return docs[:n]

    with pytest.warns(UserWarning, match="could not read on .*too many"):
        hits = _helpers.filtered_search(candidates, RARE, limit=2)
    assert [hit["id"] for hit in hits] == ["d3"]
    with pytest.raises(RuntimeError):  # the first time, it is the caller's to handle
        _helpers.filtered_search(candidates, RARE, limit=3)


@pytest.mark.filterwarnings("error")
def test_a_whole_faiss_index_is_read_without_a_warning():
    pytest.importorskip("faiss")
    collection = vd.connect("faiss").create_collection("small", dimension=2)
    collection.add_documents(_docs({N_DOCS - 1}))
    hits = collection.search([1.0, 0.0], limit=2, filter=RARE)
    assert [hit["id"] for hit in hits] == [f"d{N_DOCS - 1}"]


def test_sqlite_ranks_dot_exactly_when_norms_differ():
    pytest.importorskip("sqlite_vec")
    rng = random.Random(0)
    query = [rng.gauss(0, 1e-3) for _ in range(8)]
    docs = {f"d{i}": [rng.gauss(0, 1e3) for _ in range(8)] for i in range(200)}
    docs["zero"] = [0.0] * 8
    collection = vd.connect("sqlite_vec").create_collection(
        "dots", dimension=8, metric="dot"
    )
    for key, vector in docs.items():
        collection[key] = vd.Document(id=key, text=key, vector=vector)
    found = {hit["id"]: hit["score"] for hit in collection.search(query, limit=201)}
    exact = {k: sum(a * b for a, b in zip(query, v)) for k, v in docs.items()}
    assert found == pytest.approx(exact, rel=1e-4, abs=1e-4)
    assert next(iter(found)) == max(exact, key=exact.get)


@pytest.mark.filterwarnings("ignore:This filtered search read")
def test_a_page_larger_than_the_most_is_still_asked_for():
    assert _search_all(_docs({299}), RARE, limit=300, most=50)[1] == [300]
    many = _helpers.MAX_FILTERED_CANDIDATES  # asked at once, as before
    assert _search_all(_docs({299}), RARE, limit=many)[1] == [many * 10]


def test_every_backend_finds_a_match_that_ranks_last(client):
    collection = client.create_collection("ranked", dimension=2)
    collection.add_documents(_docs({150, N_DOCS - 1}))
    hits = list(collection.search([1.0, 0.0], limit=2, filter=RARE))
    assert [hit["id"] for hit in hits] == ["d150", "d299"]


# --------------------------------------------------------------------------- #
# Servers, by stand-ins that keep their documented limits
# --------------------------------------------------------------------------- #


class _Elasticsearch:
    """Ten hits unless ``size`` says otherwise; no window or candidates past 10,000."""

    def __init__(self, docs):
        self.docs, self.indices = list(docs), self

    def exists(self, index):
        return True

    def search(self, *, index, knn=None, query=None, size=10):
        assert size <= 10_000
        if knn:
            assert knn["k"] <= knn["num_candidates"] <= 10_000
            size = min(size, knn["k"])
        hits = [
            {
                "_id": d.id,
                "_score": 1.0,
                "_source": {"text": d.text, "metadata": d.metadata},
            }
            for d in self.docs[:size]
        ]
        return {"hits": {"hits": hits}}


class _AsyncElasticsearch(_Elasticsearch):
    async def exists(self, index):
        return True

    async def search(self, **kwargs):
        return super().search(**kwargs)


@pytest.fixture
def es():
    pytest.importorskip("elasticsearch")
    from vd.backends import elasticsearch

    return elasticsearch


def test_elasticsearch_reads_on_and_returns_more_than_ten(es):
    collection = es.ElasticsearchCollection("c", _Elasticsearch(_docs({299})))
    query = [1.0, 0.0]
    assert [h["id"] for h in collection._query(query, limit=1, filter=RARE)] == ["d299"]
    assert len(collection._query(query, limit=25, filter=None)) == 25
    lexical = collection._lexical_query("same", limit=1, filter=RARE)
    assert [h["id"] for h in lexical] == ["d299"]


def test_elasticsearch_never_asks_past_its_window(es):
    collection = es.ElasticsearchCollection("c", _Elasticsearch(_docs((), 12_000)))
    with pytest.warns(UserWarning, match="read the 10000 nearest"):
        assert collection._query([1.0, 0.0], limit=2_000, filter=RARE) == []


def test_async_elasticsearch_reads_on(es):
    fake = _AsyncElasticsearch(_docs({299}))
    collection = es.NativeAsyncElasticsearchCollection("c", fake)
    hits = asyncio.run(collection._query([1.0, 0.0], limit=1, filter=RARE))
    assert [h["id"] for h in hits] == ["d299"]


class _Atlas:
    """``$vectorSearch`` with Atlas's rule: ``limit <= numCandidates <= 10,000``."""

    def __init__(self, docs):
        self.docs = list(docs)

    def aggregate(self, pipeline):
        stage = pipeline[0]["$vectorSearch"]
        assert stage["limit"] <= stage["numCandidates"] <= 10_000
        for d in self.docs[: stage["limit"]]:
            yield {"_id": d.id, "text": d.text, "metadata": d.metadata, "score": 1.0}


def test_mongodb_reads_on_within_its_candidates():
    pytest.importorskip("pymongo")
    from vd.backends.mongodb import MongoDBCollection

    collection = MongoDBCollection("c", _Atlas(_docs({299}, 12_000)))
    query = {"vector": [1.0, 0.0], "filter": RARE, "index": "mine"}
    assert [h["id"] for h in collection._query(limit=1, **query)] == ["d299"]
    with pytest.warns(UserWarning, match="read the 200 nearest"):
        assert collection._query(limit=1, num_candidates=200, **query) == []
    with pytest.warns(UserWarning, match="read the 10000 nearest"):
        assert len(collection._query(limit=2_000, **query)) == 1


class _Postgres:
    """An HNSW index scan returns ``hnsw.ef_search`` rows (40) at most."""

    def __init__(self, docs):
        self.docs = list(docs)

    def execute(self, sql, params):
        if sql.startswith("SELECT 1 FROM information_schema"):
            self.rows = [(1,)]
            return self
        assert sql.count("%s") == len(params)
        exact = "+ 0 LIMIT" in sql
        n = params[-1] if exact else min(params[-1], 40)
        self.rows = [(d.id, d.text, d.metadata, 0.5) for d in self.docs[:n]]
        return self

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0]


def test_pgvector_reads_past_what_its_index_returns():
    pytest.importorskip("psycopg")
    pytest.importorskip("pgvector")
    from vd.backends.pgvector import PgvectorCollection

    collection = PgvectorCollection("c", _Postgres(_docs({60, 299})))
    hits = collection._query([1.0, 0.0], limit=2, filter=RARE)
    assert [h["id"] for h in hits] == ["d60", "d299"]
