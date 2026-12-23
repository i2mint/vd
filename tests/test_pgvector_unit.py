"""
Server-free unit tests for the pgvector adapter's value conversions.

The live contract tests (``test_core.py`` etc.) only run when a Postgres +
pgvector server is reachable; these run wherever the ``pgvector`` client is
installed.
"""

import re

import pytest

pytest.importorskip("pgvector")
pytest.importorskip("psycopg")

from vd.backends.pgvector import _embedding_to_list  # noqa: E402
from vd.backends.pgvector import PgvectorCollection  # noqa: E402
from vd import Document  # noqa: E402


def test_embedding_to_list_accepts_pgvector_vector():
    """pgvector-python >= 0.5 returns its own (non-iterable) Vector type (#26)."""
    from pgvector import Vector

    assert _embedding_to_list(Vector([1.0, 2.5])) == [1.0, 2.5]


def test_embedding_to_list_accepts_numpy_and_sequences():
    np = pytest.importorskip("numpy")
    assert _embedding_to_list(np.array([1.0, 2.0], dtype="float32")) == [1.0, 2.0]
    assert _embedding_to_list((1, 2)) == [1.0, 2.0]
    assert all(isinstance(x, float) for x in _embedding_to_list([1, 2]))


class _FakePostgres:
    """A connection that keeps what is committed and refuses to index wide vectors.

    As in Postgres, an error aborts the transaction: until a rollback every
    statement fails, and a commit then keeps nothing.
    """

    index_limit, table_limit = 2000, 16_000

    def __init__(self):
        self.committed, self.pending, self.aborted = [], [], False

    def execute(self, sql, params=None):
        if self.aborted:
            raise RuntimeError("current transaction is aborted")
        if sql.startswith("SELECT 1 FROM information_schema"):
            return self
        if params and params[0] == "bad":
            self.aborted = True
            raise RuntimeError("a refused row")
        so_far = str([*self.committed, *self.pending, sql])
        width = int(re.search(r"vector\((\d+)\)", so_far)[1])
        if sql.startswith("CREATE TABLE") and width > self.table_limit:
            self.aborted = True
            raise RuntimeError("dimensions for type vector cannot exceed 16000")
        if sql.startswith("CREATE INDEX") and width > self.index_limit:
            self.aborted = True
            raise RuntimeError("column cannot have more than 2000 dimensions")
        self.pending.append(sql)
        return self

    def cursor(self):
        return self

    __enter__ = cursor

    def __exit__(self, *exc):
        return None

    def executemany(self, sql, rows):
        for row in rows:
            self.execute(sql, row)

    def fetchone(self):
        return None

    def commit(self):
        if not self.aborted:
            self.committed += self.pending
        self.pending, self.aborted = [], False

    def rollback(self):
        self.pending, self.aborted = [], False


@pytest.mark.parametrize("dimension, indexed", [(3, True), (3072, False)])
def test_the_table_stays_when_its_index_cannot_be_made(dimension, indexed):
    conn = _FakePostgres()
    col = PgvectorCollection("docs", conn)
    col["a"] = Document(id="a", text="t", vector=[0.5] * dimension)
    statements = [" ".join(sql.split()[:2]) for sql in conn.committed]
    expected = ["CREATE TABLE", "CREATE INDEX", "INSERT INTO"]
    assert statements == [s for s in expected if indexed or s != "CREATE INDEX"]


def test_a_refused_table_does_not_block_the_next_collection():
    conn = _FakePostgres()
    with pytest.raises(RuntimeError, match="cannot exceed 16000"):
        PgvectorCollection("wide", conn)["a"] = Document(
            id="a", text="t", vector=[0.5] * 17_000
        )
    PgvectorCollection("docs", conn)["a"] = Document(id="a", text="t", vector=[0.5] * 3)
    assert str(conn.committed).count("INSERT") == 1


def test_a_refused_row_does_not_block_the_next_ones():
    conn = _FakePostgres()
    col = PgvectorCollection("docs", conn)
    docs = [Document(id=i, text="t", vector=[0.5] * 3) for i in ("bad", "a", "b")]
    with pytest.raises(RuntimeError, match="a refused row"):
        col.add_documents(docs)
    with pytest.raises(RuntimeError, match="a refused row"):
        col["bad"] = docs[0]
    col["a"] = docs[1]
    assert str(conn.committed).count("INSERT") == 1
