#!/usr/bin/env python
"""
Command-line interface for vd.

Provides a CLI tool for common vd operations like listing backends,
exporting/importing collections, health checks, and more.
"""

import argparse
import inspect
import os
import sys

#: The options with which an in-process backend keeps its database in a file or folder.
_PLACE_OPTIONS = ("persist_directory", "path")

#: The place that stands for a database in memory, for the backends that have one.
_IN_MEMORY = ":memory:"

#: The options with which such a backend connects to a server instead.
_ADDRESS_OPTIONS = ("url", "host", "uri", "location")


def _connection_options(backend) -> dict:
    """``{name: default}`` of what a backend's client accepts to choose a database."""
    from vd.util import get_backend

    parameters = inspect.signature(get_backend(backend).__init__).parameters.values()
    return {
        p.name: p.default
        for p in parameters
        if p.kind is p.KEYWORD_ONLY and p.name != "embedder"
    }


def _database(backend, db_options=None) -> dict:
    """
    The ``vd.connect`` arguments that the ``KEY=VALUE`` options of ``--db`` stand for.

    A key the backend does not name is refused: most adapters would ignore it, and the
    command would then run on another database than the one meant.
    """
    if not db_options:
        return {}
    known = _connection_options(backend)
    takes = ", ".join(known) or "none (it keeps nothing after the command)"
    database = {}
    for option in db_options:
        key, sep, value = option.partition("=")
        if not sep:  # not repeated in the message: it may be a pasted key
            raise ValueError(
                f"a database option is KEY=VALUE; {backend} takes: {takes}"
            )
        if key not in known:
            raise ValueError(f"{backend} cannot use {key!r}; it takes: {takes}")
        if not value:
            raise ValueError(f"the database option {key!r} has no value")
        if isinstance(known[key], int):
            if not value.isdecimal():
                raise ValueError(f"the database option {key!r} is a whole number")
            value = int(value)
        elif value == _IN_MEMORY and key in _PLACE_OPTIONS:
            if known[key] != _IN_MEMORY:
                raise ValueError(
                    f"{backend} would make a folder named {_IN_MEMORY}; leave {key!r} out "
                    "for a temporary database"
                )
        elif key in (*_PLACE_OPTIONS, "uri"):
            value = os.path.expanduser(value)
        database[key] = value
    return database


def _open_existing(backend, database: dict):
    """Connect to a database to read it; a mistyped place is an error, not a new one."""
    import vd

    for key in (*_PLACE_OPTIONS, "uri"):
        place = database.get(key, _IN_MEMORY)
        if place != _IN_MEMORY and "://" not in place and not os.path.exists(place):
            raise ValueError(f"there is no {backend} database at {place}")
    return vd.connect(backend, **database)


def _real(database: dict) -> dict:
    """``database`` with its places in full, so that two spellings of one compare equal."""
    places = {k: os.path.realpath(database[k]) for k in _PLACE_OPTIONS if k in database}
    return {**database, **places}


def _warn_if_temporary(backend, database: dict, *, flag="--db"):
    """Say so when documents were written to a database that ends with the command."""
    known = _connection_options(backend)
    place = next((option for option in _PLACE_OPTIONS if option in known), None)
    if place is None and backend != "memory":
        return  # a server, which keeps them
    named = [database.get(key) for key in (place, *_ADDRESS_OPTIONS)]
    if any(
        value and not value.startswith((_IN_MEMORY, "memory://")) for value in named
    ):
        return
    advice = (
        f"To keep them, name a database: {flag} {place}=PLACE"
        if place
        else "To keep them, use another backend"
    )
    print(
        f"Warning: {backend} used a temporary database, which ends with this command, "
        f"and the documents with it. {advice}",
        file=sys.stderr,
    )


def cmd_backends(args):
    """List available backends."""
    import vd

    vd.print_backends_table()


def cmd_install_info(args):
    """Get installation instructions for a backend."""
    import vd

    try:
        instructions = vd.get_install_instructions(args.backend)
        print(instructions)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_health_check(args):
    """Check backend health."""
    import vd

    status = vd.health_check_backend(args.backend)

    print(f"\nBackend: {status['backend']}")
    print(f"Status: {status['status']}")
    print(f"Available: {status['available']}")
    print(f"Message: {status['message']}")

    if status["details"]:
        print("\nDetails:")
        for key, value in status["details"].items():
            print(f"  {key}: {value}")


def cmd_export(args):
    """Export a collection."""
    import vd

    # Connect to backend
    database = _database(args.backend, getattr(args, "db", None))
    client = _open_existing(args.backend, database)

    # Get collection
    collection = client.get_collection(args.collection)

    # Export
    count = vd.export_collection(
        collection,
        args.output,
        format=args.format,
        include_vectors=not args.no_vectors,
    )

    print(f"✓ Exported {count} documents to {args.output}")


def cmd_import(args):
    """Import into a collection."""
    import vd

    # Connect to backend
    database = _database(args.backend, getattr(args, "db", None))
    client = vd.connect(args.backend, **database)

    # Create or get collection
    try:
        collection = client.create_collection(args.collection)
        print(f"Created new collection: {args.collection}")
    except ValueError:
        collection = client.get_collection(args.collection)
        print(f"Using existing collection: {args.collection}")

    # Import (closing the client: some backends write to disk only then)
    with client:
        count = vd.import_collection(
            collection,
            args.input,
            format=args.format,
            skip_existing=args.skip_existing,
        )

    print(f"✓ Imported {count} documents")
    _warn_if_temporary(args.backend, database)


def cmd_stats(args):
    """Show collection statistics."""
    import vd

    # Connect and get collection
    database = _database(args.backend, getattr(args, "db", None))
    client = _open_existing(args.backend, database)
    collection = client.get_collection(args.collection)

    # Get stats
    stats = vd.collection_stats(collection)

    print(f"\nCollection: {args.collection}")
    print("=" * 60)
    print(f"Total documents: {stats['total_documents']}")
    print(f"Documents with vectors: {stats['has_vectors']}")
    print(f"Average text length: {stats['avg_text_length']:.1f} chars")
    print(f"Min text length: {stats['min_text_length']}")
    print(f"Max text length: {stats['max_text_length']}")
    print(f"Total characters: {stats['total_chars']:,}")

    if stats["embedding_dimension"]:
        print(f"Embedding dimension: {stats['embedding_dimension']}")

    if stats["metadata_fields"]:
        print(f"\nMetadata fields: {', '.join(sorted(stats['metadata_fields']))}")

        if args.verbose:
            print("\nMetadata field counts:")
            for field, count in sorted(stats["metadata_field_counts"].items()):
                print(f"  {field}: {count}")


def cmd_validate(args):
    """Validate a collection."""
    import vd

    # Connect and get collection
    database = _database(args.backend, getattr(args, "db", None))
    client = _open_existing(args.backend, database)
    collection = client.get_collection(args.collection)

    # Validate
    report = vd.validate_collection(collection)

    print(f"\nCollection: {args.collection}")
    print("=" * 60)
    print(f"Valid: {report['valid']}")

    if report["issues"]:
        print(f"\nIssues ({len(report['issues'])}):")
        for issue in report["issues"]:
            print(f"  ✗ {issue}")

    if report["warnings"]:
        print(f"\nWarnings ({len(report['warnings'])}):")
        for warning in report["warnings"]:
            print(f"  ⚠ {warning}")

    print(f"\nStats:")
    for key, value in report["stats"].items():
        print(f"  {key}: {value}")


def cmd_migrate(args):
    """Migrate a collection between backends."""
    import vd
    from vd.migration import _create_or_get_target

    # Source
    source_db = _database(args.source_backend, getattr(args, "source_db", None))
    source_client = _open_existing(args.source_backend, source_db)
    source_coll = source_client.get_collection(args.source_collection)

    # Target (one client for one database: some allow no second one)
    target_db = _database(args.target_backend, getattr(args, "target_db", None))
    same_backend = args.source_backend == args.target_backend
    if same_backend and target_db and _real(source_db) == _real(target_db):
        target_client = source_client
    else:
        target_client = vd.connect(args.target_backend, **target_db)
    target_coll, created = _create_or_get_target(
        target_client,
        args.target_collection,
        source_coll,
        preserve_vectors=not args.recompute_vectors,
    )
    what = "Created" if created else "Using existing"
    print(f"{what} target collection: {args.target_collection}")

    # Progress callback
    def progress(current, total):
        pct = (current / total) * 100 if total > 0 else 0
        print(f"\rProgress: {current}/{total} ({pct:.1f}%)", end="", flush=True)

    print(f"Migrating from {args.source_backend} to {args.target_backend}...")

    # Migrate (closing the target: some backends write to disk only then)
    with target_client:
        stats = vd.migrate_collection(
            source_coll,
            target_coll,
            batch_size=args.batch_size,
            preserve_vectors=not args.recompute_vectors,
            progress_callback=progress,
        )

    print()  # New line after progress
    print("\nMigration complete!")
    print(f"  Total: {stats['total']}")
    print(f"  Migrated: {stats['migrated']}")
    print(f"  Skipped: {stats['skipped']}")
    print(f"  Failed: {stats['failed']}")

    if stats["errors"]:
        print(f"\nErrors:")
        for error in stats["errors"][:10]:  # Show first 10
            print(f"  {error}")
    _warn_if_temporary(args.target_backend, target_db, flag="--target-db")


def cmd_benchmark(args):
    """Benchmark search performance."""
    import vd

    # Connect and get collection
    database = _database(args.backend, getattr(args, "db", None))
    client = _open_existing(args.backend, database)
    collection = client.get_collection(args.collection)

    print(f"Benchmarking search on {args.collection}...")
    print(f"Running {args.queries} queries...")

    # The CLI connects without an embedder, so a text query only works on
    # embedding clients; on a vector-only collection use a stored vector instead.
    query = args.query
    try:
        list(collection.search(query, limit=1))
    except vd.EmbeddingRequiredError:
        query = next(
            (
                collection[doc_id].vector
                for doc_id in collection
                if collection[doc_id].vector
            ),
            None,
        )
        if query is None:
            print(
                "Error: collection has no vectors and no embedder is configured; "
                "cannot benchmark search.",
                file=sys.stderr,
            )
            sys.exit(1)
        print("No embedder configured: benchmarking with a stored vector as query.")

    # Benchmark
    results = vd.benchmark_search(
        collection,
        query,
        n_queries=args.queries,
        limit=args.limit,
    )

    print("\nResults:")
    print("=" * 60)
    print(f"Total time: {results['total_time']:.3f}s")
    print(f"Average latency: {results['avg_latency'] * 1000:.2f}ms")
    print(f"Min latency: {results['min_latency'] * 1000:.2f}ms")
    print(f"Max latency: {results['max_latency'] * 1000:.2f}ms")
    print(f"P50: {results['p50'] * 1000:.2f}ms")
    print(f"P95: {results['p95'] * 1000:.2f}ms")
    print(f"P99: {results['p99'] * 1000:.2f}ms")
    print(f"Throughput: {results['queries_per_second']:.1f} queries/sec")


def _add_db_option(parser, flag="--db", *, whose="the"):
    """Give a command the option that says which database to open."""
    parser.add_argument(
        flag,
        action="append",
        metavar="KEY=VALUE",
        help=f"Which database {whose} backend opens, as an option of vd.connect "
        "(persist_directory=./db for chroma, path=docs.db for sqlite_vec, "
        "url=http://localhost:6333 for qdrant); repeat for several. "
        "Without it, the backend's default",
    )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="vd - Vector Database Facades CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List available backends
  vd backends

  # Get installation instructions
  vd install chroma

  # Import a collection into a database on disk
  vd import chroma my_docs -i backup.jsonl --db persist_directory=./db

  # Export a collection
  vd export chroma my_docs -o backup.jsonl --db persist_directory=./db

  # Get collection statistics
  vd stats chroma my_docs --db persist_directory=./db

  # Migrate between backends
  vd migrate chroma my_docs sqlite_vec my_docs \\
      --source-db persist_directory=./db --target-db path=docs.db

  # Benchmark search
  vd benchmark chroma my_docs -q "test query" --db persist_directory=./db
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Backends command
    backends_parser = subparsers.add_parser(
        "backends", help="List every vector database vd knows about"
    )
    backends_parser.set_defaults(func=cmd_backends)

    # Install info command
    install_parser = subparsers.add_parser(
        "install", help="Get installation instructions"
    )
    install_parser.add_argument("backend", help="Backend name")
    install_parser.set_defaults(func=cmd_install_info)

    # Health check command
    health_parser = subparsers.add_parser("health", help="Check backend health")
    health_parser.add_argument("backend", help="Backend name")
    health_parser.set_defaults(func=cmd_health_check)

    # Export command
    export_parser = subparsers.add_parser("export", help="Export a collection")
    export_parser.add_argument("backend", help="Backend name")
    export_parser.add_argument("collection", help="Collection name")
    export_parser.add_argument("-o", "--output", required=True, help="Output file")
    export_parser.add_argument(
        "-f", "--format", choices=["jsonl", "json", "directory"], default="jsonl"
    )
    export_parser.add_argument(
        "--no-vectors", action="store_true", help="Exclude vectors"
    )
    _add_db_option(export_parser)
    export_parser.set_defaults(func=cmd_export)

    # Import command
    import_parser = subparsers.add_parser("import", help="Import into a collection")
    import_parser.add_argument("backend", help="Backend name")
    import_parser.add_argument("collection", help="Collection name")
    import_parser.add_argument("-i", "--input", required=True, help="Input file")
    import_parser.add_argument("-f", "--format", choices=["jsonl", "json", "directory"])
    import_parser.add_argument(
        "--skip-existing", action="store_true", help="Skip existing documents"
    )
    _add_db_option(import_parser)
    import_parser.set_defaults(func=cmd_import)

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show collection statistics")
    stats_parser.add_argument("backend", help="Backend name")
    stats_parser.add_argument("collection", help="Collection name")
    stats_parser.add_argument("-v", "--verbose", action="store_true")
    _add_db_option(stats_parser)
    stats_parser.set_defaults(func=cmd_stats)

    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate a collection")
    validate_parser.add_argument("backend", help="Backend name")
    validate_parser.add_argument("collection", help="Collection name")
    _add_db_option(validate_parser)
    validate_parser.set_defaults(func=cmd_validate)

    # Migrate command
    migrate_parser = subparsers.add_parser(
        "migrate", help="Migrate collection between backends"
    )
    migrate_parser.add_argument("source_backend", help="Source backend")
    migrate_parser.add_argument("source_collection", help="Source collection")
    migrate_parser.add_argument("target_backend", help="Target backend")
    migrate_parser.add_argument("target_collection", help="Target collection")
    migrate_parser.add_argument("--batch-size", type=int, default=100)
    migrate_parser.add_argument(
        "--recompute-vectors", action="store_true", help="Recompute embeddings"
    )
    _add_db_option(migrate_parser, "--source-db", whose="the source")
    _add_db_option(migrate_parser, "--target-db", whose="the target")
    migrate_parser.set_defaults(func=cmd_migrate)

    # Benchmark command
    benchmark_parser = subparsers.add_parser("benchmark", help="Benchmark search")
    benchmark_parser.add_argument("backend", help="Backend name")
    benchmark_parser.add_argument("collection", help="Collection name")
    benchmark_parser.add_argument("-q", "--query", default="test query")
    benchmark_parser.add_argument("--queries", type=int, default=100)
    benchmark_parser.add_argument("--limit", type=int, default=10)
    _add_db_option(benchmark_parser)
    benchmark_parser.set_defaults(func=cmd_benchmark)

    # Parse args
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Run command
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
