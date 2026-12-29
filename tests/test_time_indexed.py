"""Tests for vd.time_indexed.TimeIndexedCollection."""

import hashlib
from datetime import datetime, timedelta, timezone

import pytest

import vd
from vd import (
    Document,
    TimeIndexedCollection,
    connect,
    count_docs,
    mean_vector,
    parse_window,
    to_datetime,
    to_iso,
)


def fake_embed(text: str) -> list[float]:
    """Deterministic 8-dim toy embedding."""
    return [b / 128.0 - 1.0 for b in hashlib.md5(text.encode()).digest()[:8]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_to_datetime_iso_str():
    dt = to_datetime("2025-03-13T09:00:00")
    assert dt == datetime(2025, 3, 13, 9, tzinfo=timezone.utc)


def test_to_datetime_z_suffix():
    dt = to_datetime("2025-03-13T09:00:00Z")
    assert dt == datetime(2025, 3, 13, 9, tzinfo=timezone.utc)


def test_to_datetime_date_only():
    dt = to_datetime("2025-03-13")
    assert dt == datetime(2025, 3, 13, tzinfo=timezone.utc)


def test_to_datetime_epoch_int():
    dt = to_datetime(1741856400)  # 2025-03-13T09:00:00Z
    assert dt == datetime(2025, 3, 13, 9, tzinfo=timezone.utc)


def test_to_datetime_naive_assumed_utc():
    naive = datetime(2025, 3, 13, 9)
    assert to_datetime(naive).tzinfo == timezone.utc


def test_to_iso_roundtrips():
    s = to_iso("2025-03-13T09:00:00")
    assert s == "2025-03-13T09:00:00+00:00"
    assert to_datetime(s).isoformat() == s


def test_parse_window_strings():
    assert parse_window("1d") == timedelta(days=1)
    assert parse_window("4h") == timedelta(hours=4)
    assert parse_window("30m") == timedelta(minutes=30)
    assert parse_window("15s") == timedelta(seconds=15)
    assert parse_window("2w") == timedelta(weeks=2)


def test_parse_window_seconds_int():
    assert parse_window(3600) == timedelta(hours=1)


def test_parse_window_passthrough():
    td = timedelta(hours=12)
    assert parse_window(td) is td


def test_parse_window_invalid():
    with pytest.raises(ValueError):
        parse_window("1x")
    with pytest.raises(ValueError):
        parse_window("")


def test_mean_vector_basic():
    docs = [
        Document(id="a", text="", vector=[1.0, 2.0]),
        Document(id="b", text="", vector=[3.0, 4.0]),
    ]
    assert mean_vector(docs) == [2.0, 3.0]


def test_mean_vector_empty():
    assert mean_vector([]) is None


def test_mean_vector_skips_none_vectors():
    docs = [
        Document(id="a", text="", vector=[1.0, 2.0]),
        Document(id="b", text="", vector=None),
        Document(id="c", text="", vector=[3.0, 4.0]),
    ]
    assert mean_vector(docs) == [2.0, 3.0]


# ---------------------------------------------------------------------------
# TimeIndexedCollection
# ---------------------------------------------------------------------------


@pytest.fixture
def tic():
    """Empty TimeIndexedCollection over a fresh memory backend."""
    client = connect("memory", embedder=fake_embed)
    base = client.create_collection("news")
    return TimeIndexedCollection(base)


@pytest.fixture
def populated(tic):
    """A TIC pre-populated with three ordered docs across two days."""
    tic["a"] = Document(
        id="a", text="Earnings miss", metadata={"ts": "2025-03-13T09:00:00"}
    )
    tic["b"] = Document(
        id="b", text="Profit warning", metadata={"ts": "2025-03-13T15:30:00"}
    )
    tic["c"] = Document(
        id="c", text="Tariffs announced", metadata={"ts": "2025-03-14T08:00:00"}
    )
    return tic


def test_setitem_indexes_in_order(populated):
    ids = [doc.id for doc in populated.query_window()]
    assert ids == ["a", "b", "c"]


def test_setitem_canonicalizes_ts(populated):
    # Stored back in ISO form
    assert populated["a"].metadata["ts"] == "2025-03-13T09:00:00+00:00"


def test_setitem_rejects_missing_ts(tic):
    with pytest.raises(ValueError, match="missing required metadata"):
        tic["x"] = Document(id="x", text="oops", metadata={})


def test_setitem_rejects_bare_string(tic):
    with pytest.raises(ValueError, match="needs metadata"):
        tic["x"] = "plain text"


def test_delitem_removes_from_index(populated):
    del populated["b"]
    assert "b" not in populated
    ids = [doc.id for doc in populated.query_window()]
    assert ids == ["a", "c"]


def test_update_existing_key_reindexes(populated):
    populated["b"] = Document(
        id="b", text="Profit warning v2", metadata={"ts": "2025-03-14T20:00:00"}
    )
    ids = [doc.id for doc in populated.query_window()]
    assert ids == ["a", "c", "b"]


def test_query_window_inclusive_start_exclusive_end(populated):
    ids = [d.id for d in populated.query_window("2025-03-13", "2025-03-14")]
    assert ids == ["a", "b"]


def test_query_window_open_start(populated):
    ids = [d.id for d in populated.query_window(end="2025-03-14")]
    assert ids == ["a", "b"]


def test_query_window_open_end(populated):
    ids = [d.id for d in populated.query_window(start="2025-03-14")]
    assert ids == ["c"]


def test_query_window_with_filter(populated):
    # Add a tagged doc; filter to only it
    populated["d"] = Document(
        id="d",
        text="Acquisition",
        metadata={"ts": "2025-03-13T11:00:00", "kind": "M&A"},
    )
    ids = [
        d.id
        for d in populated.query_window(
            "2025-03-13", "2025-03-14", filt={"kind": "M&A"}
        )
    ]
    assert ids == ["d"]


def test_time_range(populated):
    lo, hi = populated.time_range()
    assert lo == datetime(2025, 3, 13, 9, tzinfo=timezone.utc)
    assert hi == datetime(2025, 3, 14, 8, tzinfo=timezone.utc)


def test_time_range_empty(tic):
    assert tic.time_range() is None


def test_window_iter_count_default(populated):
    out = [(s.date().isoformat(), v) for s, _, v in populated.window_iter("1d")]
    assert out == [("2025-03-13", 2), ("2025-03-14", 1)]


def test_window_iter_skip_empty(tic):
    tic["a"] = Document(id="a", text="x", metadata={"ts": "2025-03-13T00:00:00"})
    tic["b"] = Document(id="b", text="y", metadata={"ts": "2025-03-20T00:00:00"})
    out = list(tic.window_iter("1d", skip_empty=True))
    # Only the two populated days should appear
    assert [v for _, _, v in out] == [1, 1]
    assert len(out) == 2


def test_window_iter_custom_reducer(populated):
    out = [
        (s.date().isoformat(), v)
        for s, _, v in populated.window_iter("1d", reducer=mean_vector)
    ]
    # Two windows, each has a non-None mean vector of length 8
    assert [k for k, _ in out] == ["2025-03-13", "2025-03-14"]
    for _, v in out:
        assert v is not None
        assert len(v) == 8


def test_window_iter_explicit_bounds(populated):
    out = list(
        populated.window_iter(
            "1d", start="2025-03-13", end="2025-03-15", reducer=count_docs
        )
    )
    assert [v for _, _, v in out] == [2, 1]


def test_search_window_filters_by_time(populated):
    # Search for "earnings"-ish text; restrict to the 13th
    results = list(
        populated.search_window("Earnings", start="2025-03-13", end="2025-03-14")
    )
    ids = [r["id"] for r in results]
    # All results should have ts < 2025-03-14
    assert "c" not in ids
    assert "a" in ids


def test_reindex_recovers_from_external_writes():
    """If something writes directly into the underlying collection, ``reindex`` recovers."""
    client = connect("memory", embedder=fake_embed)
    base = client.create_collection("news")
    tic = TimeIndexedCollection(base)
    # Bypass the wrapper:
    base["a"] = Document(id="a", text="x", metadata={"ts": "2025-03-13T00:00:00"})
    # Wrapper is unaware until reindex
    assert list(tic.query_window()) == []
    tic.reindex()
    assert [d.id for d in tic.query_window()] == ["a"]


def test_reconstruction_across_instances():
    """Rewrapping a populated collection rebuilds the index correctly."""
    client = connect("memory", embedder=fake_embed)
    base = client.create_collection("news")
    tic1 = TimeIndexedCollection(base)
    tic1["a"] = Document(id="a", text="x", metadata={"ts": "2025-03-13T00:00:00"})
    tic1["b"] = Document(id="b", text="y", metadata={"ts": "2025-03-12T00:00:00"})
    # New wrapper over same backing store
    tic2 = TimeIndexedCollection(base)
    assert [d.id for d in tic2.query_window()] == ["b", "a"]


def test_custom_ts_field():
    client = connect("memory", embedder=fake_embed)
    base = client.create_collection("ev")
    tic = TimeIndexedCollection(base, ts_field="event_time")
    tic["a"] = Document(id="a", text="x", metadata={"event_time": "2025-03-13"})
    assert [d.id for d in tic.query_window()] == ["a"]


# ---------------------------------------------------------------------------
# Windows on every backend, and in every time zone
# ---------------------------------------------------------------------------

STAMPS = {
    "early": "2025-03-13T09:00:00Z",
    "paris": "2025-03-14T00:30:00+01:00",  # 23:30 UTC, the day before
    "tokyo": datetime(2025, 3, 14, 8, 59, tzinfo=timezone(timedelta(hours=9))),
    "later": "2025-03-14T08:00:00",
}
DAY = {"start": "2025-03-13", "end": "2025-03-14"}


def _doc(key, ts, **metadata):
    return Document(
        id=key, text=key, vector=[1.0, 0.0], metadata={"ts": ts, **metadata}
    )


def _ids(hits):
    return sorted(hit["id"] for hit in hits)


def test_search_window_on_every_backend(client):
    news = TimeIndexedCollection(client.create_collection("news", dimension=2))
    for key, ts in STAMPS.items():
        news[key] = _doc(key, ts, kind="a" if key == "tokyo" else "b")
    assert _ids(news.search_window([1.0, 0.0], **DAY)) == ["early", "paris", "tokyo"]
    assert _ids(news.search_window([1.0, 0.0], start=DAY["end"])) == ["later"]
    hits = news.search_window([1.0, 0.0], filt={"kind": "a"}, **DAY)
    assert _ids(hits) == ["tokyo"]
    assert _ids(news.search_window([1.0, 0.0])) == sorted(STAMPS)


def test_a_stored_time_is_utc_text_and_a_number(tic):
    tic["p"] = ("x", {"ts": "2025-03-13T10:00:00+01:00"})
    assert tic["p"].metadata == {
        "ts": "2025-03-13T09:00:00+00:00",
        "ts_epoch": 1741856400.0,
    }


def _old_collection(name="old"):
    """What the wrapper stored before it stored numbers."""
    base = connect("memory").create_collection(name)
    base["a"] = _doc("a", "2025-03-13T09:00:00+00:00")
    base["b"] = _doc("b", "2025-03-14T09:00:00+00:00")
    return base


def test_documents_stored_without_the_number_are_still_found():
    tic = TimeIndexedCollection(_old_collection())
    assert _ids(tic.search_window([1.0, 0.0], **DAY)) == ["a"]
    tic["c"] = _doc("c", "2025-03-13T10:00:00")  # old and new documents together
    assert _ids(tic.search_window([1.0, 0.0], **DAY)) == ["a", "c"]


def test_reindex_writes_the_number_when_asked():
    base = _old_collection()
    tic = TimeIndexedCollection(base)
    tic.reindex()
    assert "ts_epoch" not in base["a"].metadata
    tic.reindex(write=True)
    assert base["a"].metadata["ts_epoch"] == 1741856400.0
    assert list(base["a"].vector) == [1.0, 0.0]
    assert _ids(tic.search_window([1.0, 0.0], **DAY)) == ["a"]


def test_the_field_of_the_number_can_be_named():
    base = connect("memory").create_collection("named")
    tic = TimeIndexedCollection(base, epoch_field="seconds")
    tic["a"] = _doc("a", "2025-03-13T09:00:00", ts_epoch="mine")
    assert base["a"].metadata["ts_epoch"] == "mine"
    assert base["a"].metadata["seconds"] == 1741856400.0


def test_documents_written_behind_the_wrapper_are_found(client):
    base = client.create_collection("direct", dimension=2)
    news = TimeIndexedCollection(base)
    news["a"] = _doc("a", "2025-03-13T09:00:00")
    base["b"] = _doc("b", "2025-03-14T00:30:00+01:00")  # 23:30 UTC, the day before
    base["c"] = _doc("c", "2025-03-14T09:00:00")
    assert _ids(news.search_window([1.0, 0.0], **DAY)) == ["a", "b"]
    news.reindex(write=True)
    assert base["b"].metadata["ts"] == "2025-03-14T00:30:00+01:00"
    assert _ids(news.search_window([1.0, 0.0], **DAY)) == ["a", "b"]
    del base["b"]
    assert _ids(news.search_window([1.0, 0.0], **DAY)) == ["a"]


def test_a_custom_parser_reads_its_own_format_and_what_was_stored():
    def day_first(ts):
        return datetime.strptime(ts, "%d/%m/%Y")

    base = connect("memory").create_collection("days")
    base["old"] = _doc("old", "13/03/2025")
    tic = TimeIndexedCollection(base, ts_parser=day_first)
    tic["new"] = _doc("new", "13/03/2025")
    tic.reindex(write=True)
    assert base["old"].metadata["ts"] == "13/03/2025"
    again = TimeIndexedCollection(base, ts_parser=day_first)
    assert {d.id for d in again.query_window(**DAY)} == {"old", "new"}
    assert _ids(again.search_window([1.0, 0.0], **DAY)) == ["new", "old"]


def test_the_last_hours_of_the_calendar_are_a_time(tic):
    tic["end"] = ("x", {"ts": "9999-12-31T23:59:59-05:00"})
    assert [d.id for d in tic.query_window("9999-12-31")] == ["end"]


@pytest.mark.parametrize("n", [1, 40])
def test_a_rare_time_is_found_far_down_the_ranking(n):
    base = connect("memory").create_collection("many")
    for i in range(500):
        day = "13" if i >= 500 - n else "20"
        vector = [1.0, i / 500]
        base[f"d{i}"] = Document(f"d{i}", "x", vector, {"ts": f"2025-03-{day}"})
    news = TimeIndexedCollection(base)
    hits = [h["id"] for h in news.search_window([1.0, 0.0], limit=5, **DAY)]
    assert hits == [f"d{i}" for i in range(500 - n, min(500, 505 - n))]


@pytest.mark.parametrize("backend", ["memory", "faiss", "sqlite_vec"])
def test_changes_behind_the_wrapper_that_keep_the_count(backend):
    pytest.importorskip(backend.replace("memory", "vd"))
    base = connect(backend).create_collection("swap", dimension=2)
    news = TimeIndexedCollection(base)
    for key in "abc":
        news[key] = _doc(key, "2025-03-13T09:00:00")
    base["a"] = _doc("a", "2025-03-13T09:00:00+00:00", edited=True)
    del base["b"]
    base["z"] = _doc("z", "2025-03-13T10:00:00+00:00")
    assert _ids(news.search_window([1.0, 0.0], **DAY)) == ["a", "c", "z"]


def test_a_database_that_refuses_large_pages_still_answers():
    class Capped:
        def __init__(self, base):
            self.base = base

        def __getattr__(self, name):
            return getattr(self.base, name)

        def __iter__(self):
            return iter(self.base)

        def __len__(self):
            return len(self.base)

        def __getitem__(self, key):
            return self.base[key]

        def search(self, query, *, limit, **kwargs):
            if limit > 50:
                raise ValueError("limit > 50")
            return self.base.search(query, limit=limit, **kwargs)

    base = connect("memory").create_collection("capped")
    for i in range(100):
        day = 13 if i % 2 else 14
        base[f"d{i}"] = Document(f"d{i}", "x", [1.0, i / 100], {"ts": f"2025-03-{day}"})
    news = TimeIndexedCollection(Capped(base))
    with pytest.warns(UserWarning, match="limit > 50"):
        hits = _ids(news.search_window([1.0, 0.0], limit=10, **DAY))
    assert hits == ["d1", "d3", "d5", "d7", "d9"]


def test_a_parser_that_misreads_iso_does_not_change_a_stored_time():
    def day_first(ts):
        year_or_day, month, rest = ts.replace("/", "-").split("-", 2)
        if len(year_or_day) == 4:  # misread: 2025-03-04 as the 3rd of April
            return datetime(int(year_or_day), int(rest[:2]), int(month))
        return datetime(int(rest), int(month), int(year_or_day))

    base = connect("memory").create_collection("dayfirst")
    TimeIndexedCollection(base, ts_parser=day_first)["a"] = _doc("a", "04/03/2025")
    stored = dict(base["a"].metadata)
    again = TimeIndexedCollection(base, ts_parser=day_first)
    again.reindex(write=True)
    assert base["a"].metadata == stored
    assert _ids(
        again.search_window([1.0, 0.0], start="2025-03-04", end="2025-03-05")
    ) == ["a"]


def test_a_direct_change_in_the_offset_of_the_window_is_found(monkeypatch):
    base = connect("memory").create_collection("offset")
    news = TimeIndexedCollection(base)
    news["a"] = _doc("a", "2025-03-01")
    base["a"] = _doc("a", "2025-03-06T03:00:00-05:00")
    window = {"start": "2025-03-06T02:00:00-05:00", "end": "2025-03-06T04:00:00-05:00"}
    search, calls = base.search, []

    def fails_once(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ConnectionError
        return search(*args, **kwargs)

    monkeypatch.setattr(base, "search", fails_once)
    assert _ids(news.search_window([1.0, 0.0], **window)) == []  # by the number only
    assert _ids(news.search_window([1.0, 0.0], **window)) == ["a"]
