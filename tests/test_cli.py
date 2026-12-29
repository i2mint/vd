"""
Tests for :mod:`vd.cli`, driven through ``main()`` with a patched ``sys.argv``.

Each CLI command calls ``vd.connect(backend)`` itself, and a fresh memory
client is empty, so commands that read an existing collection run against a
``shared`` memory client that ``vd.connect`` is patched to return.
"""

import json
import sys

import pytest

import vd
from vd import Document
from vd import cli


def run(monkeypatch, *argv):
    """Run ``vd <argv>`` and return its exit code (0 when it does not exit)."""
    monkeypatch.setattr(sys, "argv", ["vd", *argv])
    try:
        cli.main()
    except SystemExit as exc:
        return exc.code
    return 0


@pytest.fixture
def shared(monkeypatch):
    """A memory client holding collection ``docs``, returned by every ``vd.connect``."""
    client = vd.connect("memory")
    col = client.create_collection("docs")
    col["a"] = Document(id="a", text="alpha", vector=[1.0, 0.0], metadata={"cat": "x"})
    col["b"] = Document(id="b", text="beta", vector=[0.0, 1.0], metadata={"lang": "en"})
    monkeypatch.setattr(vd, "connect", lambda backend, **kw: client)
    return client


def test_no_command_prints_help_and_exits_1(monkeypatch, capsys):
    assert run(monkeypatch) == 1
    assert "usage: vd" in capsys.readouterr().out


def test_backends_lists_memory(monkeypatch, capsys):
    assert run(monkeypatch, "backends") == 0
    assert "memory" in capsys.readouterr().out


def test_install_info(monkeypatch, capsys):
    assert run(monkeypatch, "install", "memory") == 0
    assert "Status: client library is installed." in capsys.readouterr().out


def test_install_info_unknown_backend_exits_1(monkeypatch, capsys):
    assert run(monkeypatch, "install", "no_such_backend") == 1
    assert "Error: Unknown provider 'no_such_backend'" in capsys.readouterr().err


def test_health(monkeypatch, capsys):
    assert run(monkeypatch, "health", "memory") == 0
    out = capsys.readouterr().out
    assert "Status: healthy" in out
    assert "collections_count: 0" in out


def test_health_unavailable_has_no_details(monkeypatch, capsys):
    assert run(monkeypatch, "health", "no_such_backend") == 0
    out = capsys.readouterr().out
    assert "Status: unavailable" in out
    assert "Details:" not in out


@pytest.mark.parametrize("extra, has_vectors", [((), True), (("--no-vectors",), False)])
def test_export(shared, monkeypatch, capsys, tmp_path, extra, has_vectors):
    out_file = tmp_path / "out.jsonl"
    assert (
        run(monkeypatch, "export", "memory", "docs", "-o", str(out_file), *extra) == 0
    )
    assert f"Exported 2 documents to {out_file}" in capsys.readouterr().out
    records = [json.loads(line) for line in out_file.read_text().splitlines()]
    assert [r["id"] for r in records] == ["a", "b"]
    assert all(("vector" in r) is has_vectors for r in records)


def test_export_directory_format(shared, monkeypatch, tmp_path):
    out_dir = tmp_path / "d"
    assert (
        run(
            monkeypatch,
            "export",
            "memory",
            "docs",
            "-o",
            str(out_dir),
            "-f",
            "directory",
        )
        == 0
    )
    assert (out_dir / "a.json").exists()


def test_import_into_a_new_collection(monkeypatch, capsys, tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"id": i, "text": i, "vector": [1.0, 0.0]}) for i in ("x", "y")
        )
    )
    assert run(monkeypatch, "import", "memory", "fresh", "-i", str(path)) == 0
    out = capsys.readouterr().out
    assert "Created new collection: fresh" in out
    assert "Imported 2 documents" in out


def test_import_into_an_existing_collection_skipping_existing(
    shared, monkeypatch, capsys, tmp_path
):
    path = tmp_path / "in.json"
    path.write_text(
        json.dumps(
            [
                {"id": "a", "text": "replacement", "vector": [1.0, 1.0]},
                {"id": "c", "text": "gamma", "vector": [1.0, 1.0]},
            ]
        )
    )
    assert (
        run(monkeypatch, "import", "memory", "docs", "-i", str(path), "--skip-existing")
        == 0
    )
    out = capsys.readouterr().out
    assert "Using existing collection: docs" in out
    assert "Imported 1 documents" in out
    assert shared["docs"]["a"].text == "alpha"
    assert shared["docs"]["c"].text == "gamma"


def test_stats_verbose(shared, monkeypatch, capsys):
    assert run(monkeypatch, "stats", "memory", "docs", "-v") == 0
    out = capsys.readouterr().out
    assert "Total documents: 2" in out
    assert "Embedding dimension: 2" in out
    assert "Metadata fields: cat, lang" in out
    assert "  cat: 1" in out


def test_stats_empty_collection_omits_optional_sections(shared, monkeypatch, capsys):
    shared.create_collection("empty")
    assert run(monkeypatch, "stats", "memory", "empty") == 0
    out = capsys.readouterr().out
    assert "Total documents: 0" in out
    assert "Embedding dimension" not in out
    assert "Metadata fields" not in out


def test_stats_missing_collection_errors(monkeypatch, capsys):
    # A real fresh memory client: the collection does not exist.
    assert run(monkeypatch, "stats", "memory", "ghost", "-v") == 1
    err = capsys.readouterr().err
    assert "Error: " in err and "ghost" in err
    assert "Traceback" in err  # -v prints the traceback


def test_validate_healthy(shared, monkeypatch, capsys):
    assert run(monkeypatch, "validate", "memory", "docs") == 0
    out = capsys.readouterr().out
    assert "Valid: True" in out
    assert "Issues" not in out and "Warnings" not in out
    assert "total_documents: 2" in out


def test_validate_reports_issues_and_warnings(shared, monkeypatch, capsys):
    native = shared["docs"].native
    native["blank"] = Document(id="blank", text=" ", vector=[1.0, 0.0])
    native["odd"] = Document(id="odd", text="t", vector=[1.0, 0.0, 0.0])
    assert run(monkeypatch, "validate", "memory", "docs") == 0
    out = capsys.readouterr().out
    assert "Valid: False" in out
    assert "Issues (1):" in out
    assert "Warnings (1):" in out
    assert "Document blank has empty text" in out


def test_migrate_to_new_and_existing_collection(shared, monkeypatch, capsys):
    assert (
        run(
            monkeypatch,
            "migrate",
            "memory",
            "docs",
            "memory",
            "copy",
            "--batch-size",
            "1",
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Created target collection: copy" in out
    assert "Progress: 2/2 (100.0%)" in out
    assert "Migrated: 2" in out
    assert sorted(shared["copy"]) == ["a", "b"]

    assert run(monkeypatch, "migrate", "memory", "docs", "memory", "copy") == 0
    assert "Using existing target collection: copy" in capsys.readouterr().out


def test_migrate_prints_errors(shared, monkeypatch, capsys):
    # Recomputing vectors needs an embedder; the CLI's client has none.
    assert (
        run(
            monkeypatch,
            "migrate",
            "memory",
            "docs",
            "memory",
            "copy",
            "--recompute-vectors",
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Failed: 2" in out
    assert "Errors:" in out
    assert "Error in final batch" in out


def test_benchmark_with_an_embedding_client(monkeypatch, capsys, embedder):
    client = vd.connect("memory", embedder=embedder)
    client.create_collection("docs")["a"] = "alpha"
    monkeypatch.setattr(vd, "connect", lambda backend, **kw: client)
    assert (
        run(
            monkeypatch, "benchmark", "memory", "docs", "--queries", "3", "--limit", "1"
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Running 3 queries..." in out
    assert "Throughput:" in out


def test_benchmark_against_a_vector_collection(shared, monkeypatch, capsys):
    assert run(monkeypatch, "benchmark", "memory", "docs", "--queries", "2") == 0


def test_keyboard_interrupt_exits_130(monkeypatch, capsys):
    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_backends", interrupted)
    assert run(monkeypatch, "backends") == 130
    assert "Interrupted" in capsys.readouterr().err


def test_cmd_functions_are_callable_directly(shared, capsys):
    from argparse import Namespace

    cli.cmd_stats(Namespace(backend="memory", collection="docs", verbose=False))
    assert "Total documents: 2" in capsys.readouterr().out


def test_migrate_keeps_the_metric(shared, monkeypatch, capsys):
    source = shared.create_collection("far", metric="l2")
    source["a"] = Document(id="a", text="t", vector=[1.0, 2.0])
    assert run(monkeypatch, "migrate", "memory", "far", "memory", "copy") == 0
    assert (shared["copy"].metric, shared["copy"].dimension) == ("l2", 2)


def _write_docs(path, *ids):
    path.write_text(
        "\n".join(json.dumps({"id": i, "text": i, "vector": [1.0, 0.0]}) for i in ids)
    )
    return str(path)


@pytest.mark.parametrize(
    "backend, option",
    [
        ("chroma", "persist_directory={}/db"),
        ("faiss", "path={}/db"),
        ("sqlite_vec", "path={}/docs.db"),
    ],
)
def test_import_then_export_through_a_database_on_disk(
    monkeypatch, capsys, tmp_path, backend, option
):
    try:
        vd.connect(backend)
    except Exception as error:  # the client library, or sqlite's extension support
        pytest.skip(f"{backend} cannot run here: {error}")
    db = ("--db", option.format(tmp_path))
    source = _write_docs(tmp_path / "in.jsonl", "x", "y")
    copy = tmp_path / "out.jsonl"
    assert run(monkeypatch, "import", backend, "docs", "-i", source, *db) == 0
    assert "temporary" not in capsys.readouterr().err
    assert run(monkeypatch, "export", backend, "docs", "-o", str(copy), *db) == 0
    ids = {json.loads(line)["id"] for line in copy.read_text().splitlines()}
    assert ids == {"x", "y"}


@pytest.fixture
def connections(monkeypatch):
    """The ``(backend, options)`` of every ``vd.connect``, which returns one memory client."""
    client, seen = vd.connect("memory"), []
    client.create_collection("docs")["a"] = Document(id="a", text="t", vector=[1.0])

    def connect(backend, **options):
        seen.append((backend, options))
        return client

    monkeypatch.setattr(vd, "connect", connect)
    return seen


@pytest.mark.parametrize(
    "argv",
    [
        ("stats",),
        ("validate",),
        ("benchmark", "--queries", "1"),
        ("export", "-o", "OUT"),
    ],
)
def test_every_command_opens_the_database_it_is_given(
    connections, monkeypatch, tmp_path, argv
):
    command, *rest = [str(tmp_path / "o") if a == "OUT" else a for a in argv]
    db = ("--db", "host=db.example", "--db", "port=7000")
    pytest.importorskip("redis")
    assert run(monkeypatch, command, "redis", "docs", *rest, *db) == 0
    assert connections == [("redis", {"host": "db.example", "port": 7000})]


def test_migrate_opens_two_databases(connections, monkeypatch, capsys, tmp_path):
    pytest.importorskip("chromadb")
    pytest.importorskip("faiss")
    argv = ("migrate", "chroma", "docs", "faiss", "copy")
    source = tmp_path / "a=b"
    source.mkdir()
    options = ("--source-db", f"persist_directory={source}", "--target-db", "path=f")
    assert run(monkeypatch, *argv, *options) == 0
    assert connections == [
        ("chroma", {"persist_directory": str(source)}),
        ("faiss", {"path": "f"}),
    ]
    assert "temporary" not in capsys.readouterr().err
    assert run(monkeypatch, *argv) == 0
    assert "--target-db path=PLACE" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option, message",
    [
        ("path=./db", "chroma cannot use 'path'; it takes: persist_directory"),
        ("=x", "chroma cannot use ''"),
        ("sk-secret", "is KEY=VALUE"),
        ("persist_directory=", "'persist_directory' has no value"),
        ("port=abc", "'port' is a whole number"),
        ("persist_directory=no/such/place", "there is no chroma database at"),
        ("persist_directory=:memory:", "leave 'persist_directory' out"),
    ],
)
def test_an_option_that_cannot_be_used_is_refused(
    connections, monkeypatch, capsys, option, message
):
    pytest.importorskip("chromadb")
    assert run(monkeypatch, "stats", "chroma", "docs", "--db", option) == 1
    err = capsys.readouterr().err
    assert message in err and "secret" not in err
    assert connections == []


@pytest.mark.parametrize(
    "backend, module, option, temporary",
    [
        ("chroma", "chromadb", "port=9000", True),
        ("chroma", "chromadb", "host=db.example", False),
        ("qdrant", "qdrant_client", "location=:memory:", True),
        ("qdrant", "qdrant_client", "api_key=k", True),
        ("qdrant", "qdrant_client", "url=http://db.example", False),
        ("sqlite_vec", "sqlite_vec", "path=:memory:", True),
        ("lancedb", "lancedb", "path=memory://x", True),
        ("faiss", "faiss", "path=~/db", False),
    ],
)
def test_the_warning_goes_by_the_database_and_not_by_the_option(
    connections, monkeypatch, capsys, tmp_path, backend, module, option, temporary
):
    pytest.importorskip(module)
    source = _write_docs(tmp_path / "in.jsonl", "b")
    argv = ("import", backend, "fresh", "-i", source, "--db", option)
    assert run(monkeypatch, *argv) == 0
    assert ("temporary" in capsys.readouterr().err) is temporary
    assert "~" not in str(connections)


@pytest.mark.parametrize(
    "backend, module", [("qdrant", "qdrant_client"), ("faiss", "faiss")]
)
def test_migrate_within_one_database(monkeypatch, capsys, tmp_path, backend, module):
    pytest.importorskip(module)
    place = f"path={tmp_path / 'db'}"
    source = _write_docs(tmp_path / "in.jsonl", "a", "b")
    assert run(monkeypatch, "import", backend, "docs", "-i", source, "--db", place) == 0
    argv = ("migrate", backend, "docs", backend, "copy")
    same = f"path={tmp_path / 'other' / '..' / 'db'}"
    (tmp_path / "other").mkdir()
    assert run(monkeypatch, *argv, "--source-db", place, "--target-db", same) == 0
    capsys.readouterr()
    assert run(monkeypatch, "stats", backend, "copy", "--db", place) == 0
    assert "2" in capsys.readouterr().out


def test_import_into_a_temporary_database_says_so(monkeypatch, capsys, tmp_path):
    source = _write_docs(tmp_path / "in.jsonl", "x")
    assert run(monkeypatch, "import", "memory", "docs", "-i", source) == 0
    captured = capsys.readouterr()
    assert "Imported 1 documents" in captured.out
    assert "Warning: memory used a temporary database" in captured.err
    assert run(monkeypatch, "stats", "memory", "docs", "--db", "path=x") == 1
    assert "keeps nothing" in capsys.readouterr().err


def test_migrate_into_a_database_on_disk_keeps_the_documents(
    shared, monkeypatch, tmp_path
):
    pytest.importorskip("faiss")
    memory, real = shared, vd.util.connect
    monkeypatch.setattr(
        vd, "connect", lambda b, **kw: memory if b == "memory" else real(b, **kw)
    )
    place = ("--target-db", f"path={tmp_path / 'db'}")
    assert run(monkeypatch, "migrate", "memory", "docs", "faiss", "docs", *place) == 0
    assert set(real("faiss", path=str(tmp_path / "db"))["docs"]) == {"a", "b"}


@pytest.mark.parametrize(
    "options, host, port",
    [
        ({}, "localhost", 8080),
        ({"port": 9000}, "localhost", 9000),
        ({"host": "h", "port": 9000}, "h", 9000),
        ({"url": "http://db.example:8081"}, "db.example", 8081),
        ({"url": "db.example"}, "db.example", 8080),
    ],
)
def test_weaviate_connects_where_it_is_told(monkeypatch, options, host, port):
    pytest.importorskip("weaviate")
    from vd.backends import weaviate as adapter

    seen = []
    monkeypatch.setattr(
        adapter.weaviate, "connect_to_local", lambda **address: seen.append(address)
    )
    adapter.WeaviateClient(**options)
    assert seen == [{"host": host, "port": port, "grpc_port": 50051}]
    with pytest.raises(ValueError, match="needs api_key="):
        adapter.WeaviateClient(url="https://x.weaviate.cloud")
