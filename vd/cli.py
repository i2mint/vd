#!/usr/bin/env python
"""
Command-line interface for vd.

Provides a CLI tool for common vd operations like listing backends,
exporting/importing collections, health checks, and more.
"""

import argparse
import inspect
import sys

#: The options with which an in-process backend keeps its database in a file or folder.
_PLACE_OPTIONS = ("persist_directory", "path")


def _connection_options(backend) -> dict:
    """``{name: default}`` of what a backend's client accepts to choose a database."""
    from vd.util import get_backend

    parameters = inspect.signature(get_backend(backend).__init__).parameters.values()
    return {
        p.name: p.default
        for p in parameters
        if p.kind is p.KEYWORD_ONLY and p.name != "embedder"
    }


def _connect(backend, db_options=None):
    """
    Connect to ``backend``, with the ``KEY=VALUE`` options of ``--db`` if any.

    A key the backend does not name is refused: most adapters would ignore it, and the
    command would then run on another database than the one meant.
    """
    import vd

    if not db_options:
        return vd.connect(backend)
    known = _connection_options(backend)
    kwargs = {}
    for option in db_options:
        key, sep, value = option.partition("=")
        if not sep or key not in known:
            takes = ", ".join(known) or "none (it keeps nothing after the command)"
            raise ValueError(
                f"{backend} cannot use {key!r}: options are KEY=VALUE, "
                f"and the keys {backend} takes are: {takes}"
            )
        kwargs[key] = int(value) if isinstance(known[key], int) else value
    return vd.connect(backend, **kwargs)


def _warn_if_temporary(backend, db_options, *, flag="--db"):
    """Say so when documents were written to a database that ends with the command."""
    if db_options:
        return
    place = next((o for o in _PLACE_OPTIONS if o in _connection_options(backend)), None)
    if place is None and backend != "memory":
        return  # a server, which keeps them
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
    client = _connect(args.backend, getattr(args, "db", None))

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
    client = _connect(args.backend, getattr(args, "db", None))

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
    _warn_if_temporary(args.backend, getattr(args, "db", None))


def cmd_stats(args):
    """Show collection statistics."""
    import vd

    # Connect and get collection
    client = _connect(args.backend, getattr(args, "db", None))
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
    client = _connect(args.backend, getattr(args, "db", None))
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
    source_client = _connect(args.source_backend, getattr(args, "source_db", None))
    source_coll = source_client.get_collection(args.source_collection)

    # Target
    target_client = _connect(args.target_backend, getattr(args, "target_db", None))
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
    _warn_if_temporary(
        args.target_backend, getattr(args, "target_db", None), flag="--target-db"
    )


def cmd_benchmark(args):
    """Benchmark search performance."""
    import vd

    # Connect and get collection
    client = _connect(args.backend, getattr(args, "db", None))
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
