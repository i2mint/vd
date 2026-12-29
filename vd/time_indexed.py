"""
Time-indexed vector collection wrapper.

Wraps any vd ``Collection`` and adds an in-memory sorted ``(timestamp, id)``
index, enabling efficient retrieval by time window, fixed-window aggregation
(daily/hourly buckets), and time-bounded semantic search.

The wrapper is backend-agnostic: it works with any object that satisfies the
vd ``Collection`` protocol (``MutableMapping`` + ``search``). A timestamp is
stored in the document's metadata twice: as an ISO-8601 string in UTC, to read,
and as a number (seconds since 1970, under ``"<ts_field>_epoch"``), to filter on:
several databases (Qdrant, Chroma, Pinecone) compare numbers only.

Examples
--------
>>> from vd import connect, Document
>>> import hashlib
>>> def fake_embed(t):  # 8-dim deterministic toy embedding
...     return [b / 128.0 - 1.0 for b in hashlib.md5(t.encode()).digest()[:8]]
>>> client = connect('memory', embedder=fake_embed)
>>> news = TimeIndexedCollection(client.create_collection('news'))
>>> news['a'] = Document(id='a', text='Earnings miss',
...                      metadata={'ts': '2025-03-13T09:00:00'})
>>> news['b'] = Document(id='b', text='Profit warning',
...                      metadata={'ts': '2025-03-13T15:30:00'})
>>> news['c'] = Document(id='c', text='Tariffs announced',
...                      metadata={'ts': '2025-03-14T08:00:00'})
>>> [d.id for d in news.query_window('2025-03-13', '2025-03-14')]
['a', 'b']
>>> # Count documents per day
>>> [(s.date().isoformat(), v) for s, _, v in
...  news.window_iter(window='1d', reducer=len)]
[('2025-03-13', 2), ('2025-03-14', 1)]
"""

import bisect
from collections.abc import Callable, Iterable, Iterator, MutableMapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence, Union

from vd.backends._helpers import (
    apply_client_filter,
    filtered_search,
    warn_not_read_on,
)
from vd.base import Document, Filter, Vector


# Public type alias for anything we accept as a timestamp.
TimestampLike = Union[str, datetime, int, float]


def to_datetime(ts: TimestampLike) -> datetime:
    """Coerce a timestamp-like value into a tz-aware UTC ``datetime``.

    Accepts ISO-8601 strings (with or without timezone), date-only strings
    (``"2025-03-13"``), epoch seconds (int or float), and ``datetime`` objects.
    Naive datetimes / strings are assumed UTC.

    >>> to_datetime('2025-03-13T09:00:00').isoformat()
    '2025-03-13T09:00:00+00:00'
    >>> to_datetime('2025-03-13').isoformat()
    '2025-03-13T00:00:00+00:00'
    >>> to_datetime(1741856400).isoformat()
    '2025-03-13T09:00:00+00:00'
    >>> to_datetime('2025-03-13T10:00:00+01:00').isoformat()
    '2025-03-13T09:00:00+00:00'
    """
    ts = _aware(ts)
    try:
        return ts.astimezone(timezone.utc)
    except OverflowError:  # in the first or last hours that a datetime can hold
        return ts


def _aware(ts: TimestampLike) -> datetime:
    """``ts`` as a tz-aware ``datetime``, in the offset it is written with."""
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(float(ts), tz=timezone.utc)
    if isinstance(ts, str):
        s = ts.strip()
        # Allow trailing 'Z' (Python <3.11 doesn't parse it)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            # date-only fallback
            dt = datetime.strptime(s, "%Y-%m-%d")
        return _aware(dt)
    raise TypeError(f"Cannot coerce {ts!r} ({type(ts).__name__}) to datetime")


def to_iso(ts: TimestampLike) -> str:
    """ISO-8601 (UTC) string suitable for cross-backend metadata storage.

    >>> to_iso('2025-03-13T09:00:00')
    '2025-03-13T09:00:00+00:00'
    """
    return to_datetime(ts).isoformat()


# Window-step parser ----------------------------------------------------------

_WINDOW_UNITS = {
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}


def parse_window(window: Union[str, timedelta, int, float]) -> timedelta:
    """Parse a window spec into a ``timedelta``.

    Strings use a trailing unit char: ``"1d"``, ``"4h"``, ``"30m"``, ``"15s"``,
    ``"1w"``. Numbers are treated as seconds. A ``timedelta`` is returned as-is.

    >>> parse_window('1d') == timedelta(days=1)
    True
    >>> parse_window('4h') == timedelta(hours=4)
    True
    >>> parse_window(3600) == timedelta(hours=1)
    True
    """
    if isinstance(window, timedelta):
        return window
    if isinstance(window, (int, float)):
        return timedelta(seconds=float(window))
    if isinstance(window, str):
        s = window.strip().lower()
        if not s:
            raise ValueError("empty window spec")
        unit = s[-1]
        if unit not in _WINDOW_UNITS:
            raise ValueError(f"unknown window unit {unit!r} in {window!r}")
        n = float(s[:-1])
        return timedelta(**{_WINDOW_UNITS[unit]: n})
    raise TypeError(f"Cannot parse window spec {window!r}")


# Reducers --------------------------------------------------------------------


def _vec_or_none(doc: Document) -> Optional[Vector]:
    return doc.vector


def mean_vector(docs: Iterable[Document]) -> Optional[list[float]]:
    """Element-wise mean of document embeddings. ``None`` if empty / no vectors.

    >>> from vd.base import Document
    >>> mean_vector([
    ...     Document(id='a', text='', vector=[1.0, 2.0]),
    ...     Document(id='b', text='', vector=[3.0, 4.0]),
    ... ])
    [2.0, 3.0]
    >>> mean_vector([]) is None
    True
    """
    total: list[float] = []
    n = 0
    for d in docs:
        v = d.vector
        if v is None:
            continue
        if not total:
            total = list(v)
        else:
            for i, x in enumerate(v):
                total[i] += x
        n += 1
    if n == 0:
        return None
    return [x / n for x in total]


def count_docs(docs: Iterable[Document]) -> int:
    """``len`` reducer that also handles generator inputs.

    >>> count_docs(iter([1, 2, 3]))
    3
    """
    return sum(1 for _ in docs)


# Core wrapper ---------------------------------------------------------------


@dataclass
class WindowSlice:
    """A time window: ``[start, end)``."""

    start: datetime
    end: datetime


class TimeIndexedCollection(MutableMapping):
    """Time-indexed wrapper over any vd ``Collection``.

    Maintains a sorted ``(ts_epoch, id)`` index alongside the underlying
    collection. Each stored document MUST carry a timestamp in its metadata
    under ``ts_field`` (default ``"ts"``). The stored value is normalized to
    an ISO-8601 string in UTC, and stored as a number too, under
    ``epoch_field``: that is what :meth:`search_window` filters on.

    Parameters
    ----------
    collection
        Any vd Collection (MutableMapping + ``search``).
    ts_field
        Metadata key holding the timestamp.
    ts_parser
        Optional custom parser ``Any -> datetime``. Defaults to
        :func:`to_datetime`. A naive datetime counts as UTC.
    epoch_field
        Metadata key for the time as a number (seconds since 1970). Defaults to
        ``"<ts_field>_epoch"``. The wrapper owns it: it overwrites what is there.

    Notes
    -----
    The index is rebuilt on construction from whatever the underlying
    collection already contains (so the wrapper is safe to re-wrap a persisted
    collection across process restarts).

    After a change made directly in the underlying collection, call :meth:`reindex`.
    Until then :meth:`query_window` does not see it, and :meth:`search_window` can miss
    it on a database that compares numbers only.

    Documents stored without ``epoch_field`` (by an earlier version, or directly) are
    found too, but while there are any, :meth:`search_window` filters the results itself.
    ``reindex(write=True)`` adds the number to them.
    """

    def __init__(
        self,
        collection: MutableMapping,
        *,
        ts_field: str = "ts",
        ts_parser: Callable[[Any], datetime] = to_datetime,
        epoch_field: Optional[str] = None,
    ):
        self._coll = collection
        self._ts_field = ts_field
        self._epoch_field = epoch_field or f"{ts_field}_epoch"
        self._ts_parser = ts_parser
        self._ids: set[str] = set()  # of all documents, with a time or without
        self._without_epoch: set[str] = set()
        self._text_is_refused = False  # by the database, in a comparison
        self._index: list[tuple[float, str]] = []
        self._ts_by_id: dict[str, float] = {}
        self._reindex_from_collection()

    def _parse(self, ts: Any) -> datetime:
        return to_datetime(self._ts_parser(ts))

    def _stored_time(self, metadata: dict) -> Optional[float]:
        """The time (epoch seconds) that stored metadata says, or None."""
        ts = metadata.get(self._ts_field)
        epochs = []
        for parse in (to_datetime, self._parse):
            try:
                epochs.append(parse(ts).timestamp())
            except Exception:
                epochs.append(None)
        # The wrapper stores ISO text, which a custom parser may misread or not read.
        # The number beside it tells that the text is the wrapper's.
        iso, parsed = epochs
        written_here = iso is not None and iso == metadata.get(self._epoch_field)
        return iso if written_here or parsed is None else parsed

    def _time_metadata(self, ts: datetime) -> dict:
        """The metadata that says ``ts``: once to read, once to filter on."""
        return {self._ts_field: ts.isoformat(), self._epoch_field: ts.timestamp()}

    # --- index lifecycle ----------------------------------------------------

    def _reindex_from_collection(self) -> None:
        items: list[tuple[float, str]] = []
        self._ids, self._without_epoch = set(), set()
        for doc_id in self._coll:
            self._ids.add(doc_id)
            doc = self._coll[doc_id]
            ts_epoch = self._stored_time(getattr(doc, "metadata", None) or {})
            if ts_epoch is None:
                continue
            items.append((ts_epoch, doc_id))
            if doc.metadata.get(self._epoch_field) != ts_epoch:
                self._without_epoch.add(doc_id)
        items.sort()
        self._index = items
        self._ts_by_id = {doc_id: ts for ts, doc_id in items}

    def reindex(self, *, write: bool = False) -> None:
        """Force-rebuild the in-memory time index from the underlying collection.

        With ``write=True``, also store the time as a number in the documents that lack
        it (each is written again, with the vector it has; nothing else changes).
        """
        self._reindex_from_collection()
        if write:
            for doc_id in list(self._without_epoch):
                doc = self._coll[doc_id]
                number = {self._epoch_field: self._ts_by_id[doc_id]}
                doc.metadata = {**doc.metadata, **number}
                self._coll[doc_id] = doc
                self._without_epoch.discard(doc_id)

    def _index_insert(self, ts: float, doc_id: str) -> None:
        bisect.insort(self._index, (ts, doc_id))
        self._ts_by_id[doc_id] = ts

    def _index_remove(self, doc_id: str) -> None:
        ts = self._ts_by_id.pop(doc_id, None)
        if ts is None:
            return
        idx = bisect.bisect_left(self._index, (ts, doc_id))
        if idx < len(self._index) and self._index[idx] == (ts, doc_id):
            self._index.pop(idx)

    # --- MutableMapping interface ------------------------------------------

    def __setitem__(self, key: str, value: Union[str, Document, tuple]) -> None:
        # Normalize string-valued writes (text only) — caller must put ts in metadata.
        if isinstance(value, str):
            raise ValueError(
                f"TimeIndexedCollection needs metadata['{self._ts_field}']; "
                f"pass a Document or include ts metadata explicitly."
            )
        # Extract ts from incoming value's metadata (the underlying collection
        # may convert tuple→Document, so we extract first).
        if isinstance(value, Document):
            metadata = dict(value.metadata)
        elif (
            isinstance(value, tuple) and len(value) >= 2 and isinstance(value[-1], dict)
        ):
            metadata = dict(value[-1])
        else:
            raise ValueError(
                f"Unsupported value type for TimeIndexedCollection: {type(value)!r}"
            )

        ts_raw = metadata.get(self._ts_field)
        if ts_raw is None:
            raise ValueError(
                f"Document {key!r} is missing required metadata field "
                f"{self._ts_field!r}"
            )
        ts_dt = self._parse(ts_raw)
        # Canonicalize the metadata field to ISO so backend filters are stable.
        if isinstance(value, Document):
            value.metadata = {**value.metadata, **self._time_metadata(ts_dt)}
        elif isinstance(value, tuple):
            md = {**value[-1], **self._time_metadata(ts_dt)}
            value = value[:-1] + (md,)

        self._index_remove(key)  # in case of update
        self._coll[key] = value
        self._index_insert(ts_dt.timestamp(), key)
        self._ids.add(key)
        self._without_epoch.discard(key)

    def __getitem__(self, key: str) -> Document:
        return self._coll[key]

    def __delitem__(self, key: str) -> None:
        self._index_remove(key)
        del self._coll[key]
        self._ids.discard(key)
        self._without_epoch.discard(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._coll)

    def __len__(self) -> int:
        return len(self._coll)

    @property
    def name(self) -> str:
        return getattr(self._coll, "name", "<unnamed>")

    @property
    def base(self) -> MutableMapping:
        """The wrapped underlying collection."""
        return self._coll

    # --- time-window operations --------------------------------------------

    def time_range(self) -> Optional[tuple[datetime, datetime]]:
        """Return ``(min_ts, max_ts)`` as aware datetimes, or None if empty.

        >>> from vd import connect, Document
        >>> import hashlib
        >>> emb = lambda t: [b/128.0-1.0 for b in hashlib.md5(t.encode()).digest()[:4]]
        >>> col = connect('memory', embedder=emb).create_collection('t')
        >>> t = TimeIndexedCollection(col)
        >>> t['a'] = Document(id='a', text='x', metadata={'ts': '2025-01-01'})
        >>> t['b'] = Document(id='b', text='y', metadata={'ts': '2025-03-01'})
        >>> [d.isoformat() for d in t.time_range()]
        ['2025-01-01T00:00:00+00:00', '2025-03-01T00:00:00+00:00']
        """
        if not self._index:
            return None
        lo = datetime.fromtimestamp(self._index[0][0], tz=timezone.utc)
        hi = datetime.fromtimestamp(self._index[-1][0], tz=timezone.utc)
        return lo, hi

    def query_window(
        self,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
        *,
        filt: Optional[Filter] = None,
    ) -> Iterator[Document]:
        """Yield documents with ``start <= ts < end``, in chronological order.

        ``start`` / ``end`` may be ``None`` for half-open infinity. ``filt`` is
        an optional MongoDB-style predicate applied to document metadata,
        evaluated client-side (so it works on any backend).
        """
        lo = to_datetime(start).timestamp() if start is not None else float("-inf")
        hi = to_datetime(end).timestamp() if end is not None else float("inf")
        i_lo = bisect.bisect_left(self._index, (lo, ""))
        i_hi = bisect.bisect_left(self._index, (hi, ""))
        for _, doc_id in self._index[i_lo:i_hi]:
            doc = self._coll[doc_id]
            if filt is None or _match_filter(doc.metadata, filt):
                yield doc

    def window_iter(
        self,
        window: Union[str, timedelta, int, float] = "1d",
        *,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
        reducer: Callable[[Iterable[Document]], Any] = count_docs,
        skip_empty: bool = False,
        align: bool = True,
    ) -> Iterator[tuple[datetime, datetime, Any]]:
        """Yield ``(window_start, window_end, reducer_value)`` over fixed windows.

        Parameters
        ----------
        window
            Window size. See :func:`parse_window` for accepted forms.
        start, end
            Override the data range. Default: actual min/max ts in the index.
        reducer
            Callable taking the iterable of in-window ``Document`` objects. Default
            is :func:`count_docs`. See also :func:`mean_vector`.
        skip_empty
            If True, omit windows that contained zero documents.
        align
            If True (default), align ``start`` to the previous midnight (for
            daily windows) or to ``window``-rounded boundary so downstream
            joins are clean. If False, use the literal ``start``.
        """
        step = parse_window(window)
        tr = self.time_range()
        if tr is None and (start is None or end is None):
            return
        data_lo, data_hi = tr if tr else (None, None)
        win_start = to_datetime(start) if start is not None else data_lo
        win_end = (
            to_datetime(end)
            if end is not None
            else (data_hi + timedelta(seconds=1) if data_hi else win_start + step)
        )
        if align:
            win_start = _align_floor(win_start, step)
        cur = win_start
        while cur < win_end:
            nxt = cur + step
            docs = list(self.query_window(cur, nxt))
            if skip_empty and not docs:
                cur = nxt
                continue
            yield cur, nxt, reducer(docs)
            cur = nxt

    def search_window(
        self,
        query: Union[str, Sequence[float]],
        *,
        start: Optional[TimestampLike] = None,
        end: Optional[TimestampLike] = None,
        limit: int = 10,
        filt: Optional[Filter] = None,
        **kwargs,
    ) -> Iterator[dict]:
        """Semantic search restricted to a time window.

        The database filters on ``epoch_field``, when every document has it, and on the
        ISO text too where it can compare text, for a document that was changed directly
        in it. Otherwise the window is applied to the results, reading on until ``limit``
        are found: as exact, but slower.
        """
        lo = to_datetime(start).timestamp() if start is not None else float("-inf")
        hi = to_datetime(end).timestamp() if end is not None else float("inf")
        ops = {"$gte": start, "$lt": end}
        number = {
            op: to_datetime(t).timestamp() for op, t in ops.items() if t is not None
        }
        # as the wrapper writes it, and as a direct change in the caller's offset would
        texts = [
            {op: iso(t) for op, t in ops.items() if t is not None}
            for iso in (to_iso, lambda t: _aware(t).isoformat())
        ]

        def in_window(metadata: dict) -> bool:
            ts = self._stored_time(metadata)
            return ts is not None and lo <= ts < hi

        def hits(window: Filter) -> list[dict]:
            both = {"$and": [window, filt]} if window and filt else window or filt or {}

            def nearest(n: int) -> list[dict]:
                return list(self._coll.search(query, limit=n, filter=both, **kwargs))

            return _search_on(nearest, in_window if number else None, limit=limit)

        by_number: Filter = {self._epoch_field: number}
        by_text = [{self._ts_field: text} for text in texts]
        if by_text[0] == by_text[1]:
            del by_text[1]
        by_either: Filter = {"$or": [by_number, *by_text]}
        if not number or self._without_epoch or len(self._coll) != len(self._ids):
            found = hits({})
        elif self._text_is_refused:
            found = hits(by_number)
        else:
            try:
                found = hits(by_either)
            except Exception as error:  # several databases compare numbers only
                found = hits(by_number)
                self._text_is_refused = isinstance(error, (ValueError, TypeError))
        yield from found


def _search_on(
    nearest: Callable[[int], list[dict]],
    keep: Optional[Callable[[dict], bool]],
    *,
    limit: int,
) -> list[dict]:
    """The ``limit`` nearest results whose metadata ``keep`` accepts.

    It asks for ``limit`` first, which every database allows, and reads on only when some
    of those were not kept.
    """
    found = nearest(limit)
    if keep is None:
        return found
    hits = apply_client_filter(found, keep, limit=limit)
    if len(hits) >= limit or len(found) < limit:
        return hits
    try:
        return filtered_search(nearest, keep, limit=limit)
    except Exception as error:
        warn_not_read_on(error)
        return hits


# Window alignment helper -----------------------------------------------------


def _align_floor(dt: datetime, step: timedelta) -> datetime:
    """Floor ``dt`` to the nearest step boundary (UTC epoch-aligned).

    >>> _align_floor(datetime(2025, 3, 13, 14, 30, tzinfo=timezone.utc),
    ...              timedelta(days=1)).isoformat()
    '2025-03-13T00:00:00+00:00'
    >>> _align_floor(datetime(2025, 3, 13, 14, 30, tzinfo=timezone.utc),
    ...              timedelta(hours=4)).isoformat()
    '2025-03-13T12:00:00+00:00'
    """
    epoch_s = dt.timestamp()
    step_s = step.total_seconds()
    aligned = (epoch_s // step_s) * step_s
    return datetime.fromtimestamp(aligned, tz=timezone.utc)


# Lightweight client-side filter (subset of MongoDB syntax) ------------------


def _match_filter(metadata: dict, filt: Filter) -> bool:
    """Subset of the memory-backend filter: equality, $gte/$lte/$gt/$lt/$eq/$ne/$in, $and/$or."""
    for key, cond in filt.items():
        if key == "$and":
            if not all(_match_filter(metadata, f) for f in cond):
                return False
        elif key == "$or":
            if not any(_match_filter(metadata, f) for f in cond):
                return False
        elif isinstance(cond, dict):
            value = metadata.get(key)
            if value is None:
                return False
            for op, op_value in cond.items():
                if op == "$gte" and not (value >= op_value):
                    return False
                elif op == "$lte" and not (value <= op_value):
                    return False
                elif op == "$gt" and not (value > op_value):
                    return False
                elif op == "$lt" and not (value < op_value):
                    return False
                elif op == "$eq" and not (value == op_value):
                    return False
                elif op == "$ne" and not (value != op_value):
                    return False
                elif op == "$in":
                    if isinstance(value, list):
                        if not any(v in op_value for v in value):
                            return False
                    else:
                        if value not in op_value:
                            return False
        else:
            if metadata.get(key) != cond:
                return False
    return True
