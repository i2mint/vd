"""
Migration utilities for moving data between backends.

Provides functions to migrate collections between different vector database
backends while preserving all data, metadata, and embeddings.
"""

import copy
from typing import Any, Callable, Optional, Union

from vd.base import Client, Collection, Document


def migrate_collection(
    source_collection: Collection,
    target_collection: Collection,
    *,
    batch_size: int = 100,
    preserve_vectors: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """
    Migrate a collection from one backend to another.

    Parameters
    ----------
    source_collection : Collection
        Source collection to migrate from
    target_collection : Collection
        Target collection to migrate to
    batch_size : int, default 100
        Number of documents to migrate per batch
    preserve_vectors : bool, default True
        Whether to preserve pre-computed vectors
    progress_callback : callable, optional
        Function called with (current, total) to report progress
    skip_existing : bool, default False
        If True, skip documents that already exist in target

    Returns
    -------
    dict
        Migration statistics with keys:
        - total: Total documents in source
        - migrated: Number of documents migrated
        - skipped: Number of documents skipped
        - failed: Number of failures
        - errors: List of error messages

    Examples
    --------
    >>> import vd
    >>> # Create source and target
    >>> source_client = vd.connect('memory')  # doctest: +SKIP
    >>> target_client = vd.connect('chroma', persist_directory='./data')  # doctest: +SKIP
    >>> source = source_client.get_collection('my_docs')  # doctest: +SKIP
    >>> target = target_client.create_collection('my_docs')  # doctest: +SKIP
    >>>
    >>> # Migrate
    >>> stats = vd.migrate_collection(source, target)  # doctest: +SKIP
    >>> print(f"Migrated {stats['migrated']} documents")  # doctest: +SKIP
    """
    stats = {
        "total": len(source_collection),
        "migrated": 0,
        "skipped": 0,
        "failed": 0,
        "errors": [],
    }

    batch = []
    processed = 0

    def flush(batch, label="batch"):
        """Write a batch; when it is refused, its documents one by one, so that one bad
        document does not keep the others out."""
        try:
            target_collection.add_documents(batch)
        except Exception as batch_error:
            errors = []
            for doc in batch if len(batch) > 1 else ():
                try:
                    target_collection.add_documents([doc])
                except Exception as e:
                    errors.append((doc.id, str(e)))
            n_failed = len(errors) if len(batch) > 1 else 1
            if n_failed == len(batch) and len({e for _, e in errors}) <= 1:
                # not one document's fault
                stats["errors"].append(f"Error in {label}: {batch_error}")
            else:
                stats["errors"].extend(f"Error migrating {i}: {e}" for i, e in errors)
            stats["failed"] += n_failed
            stats["migrated"] += len(batch) - n_failed
        else:
            stats["migrated"] += len(batch)

    for doc_id in source_collection:
        try:
            # Check if should skip
            if skip_existing and doc_id in target_collection:
                stats["skipped"] += 1
                processed += 1
                if progress_callback:
                    progress_callback(processed, stats["total"])
                continue

            # Get source document
            doc = source_collection[doc_id]

            # Optionally clear vectors to force re-embedding
            # (work on a copy: the source document must not be mutated)
            doc = copy.copy(doc)
            doc.metadata = dict(doc.metadata or {})
            if not preserve_vectors:
                doc.vector = None

            batch.append(doc)

            # Flush batch
            if len(batch) >= batch_size:
                full, batch = batch, []
                flush(full)
                processed += len(full)

                if progress_callback:
                    progress_callback(processed, stats["total"])

        except Exception as e:
            stats["failed"] += 1
            stats["errors"].append(f"Error migrating {doc_id}: {str(e)}")
            processed += 1
            if progress_callback:
                progress_callback(processed, stats["total"])

    # Flush remaining
    if batch:
        flush(batch, "final batch")
        processed += len(batch)
        if progress_callback:
            progress_callback(processed, stats["total"])

    return stats


def _create_or_get_target(
    client: Client, name: str, source: Collection, *, preserve_vectors: bool = True
) -> tuple[Collection, bool]:
    """
    The collection to migrate ``source`` into, and whether it was created here.

    A new collection gets the source's metric, so that it ranks the same way, and
    its dimension, unless the vectors are to be recomputed (the target's embedder
    then decides). An existing collection keeps its own.
    """
    config: dict[str, Any] = {}
    metric = getattr(source, "metric", None)
    if metric:
        config["metric"] = metric
    dimension = getattr(source, "dimension", None)
    if dimension and preserve_vectors:
        config["dimension"] = dimension
    try:
        return client.create_collection(name, **config), True
    except ValueError:
        try:
            return client.get_collection(name), False
        except KeyError:
            pass
        raise  # not "already exists": the target refused the name or the settings


def migrate_client(
    source_client: Client,
    target_client: Client,
    *,
    collection_names: Optional[list[str]] = None,
    batch_size: int = 100,
    preserve_vectors: bool = True,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> dict[str, Any]:
    """
    Migrate all (or selected) collections from one client to another.

    Parameters
    ----------
    source_client : Client
        Source database client
    target_client : Client
        Target database client
    collection_names : list of str, optional
        Specific collections to migrate. If None, migrates all.
    batch_size : int, default 100
        Batch size for migration
    preserve_vectors : bool, default True
        Whether to preserve vectors
    progress_callback : callable, optional
        Function called with (collection_name, current, total)

    Returns
    -------
    dict
        Overall migration statistics

    Examples
    --------
    >>> import vd
    >>> source = vd.connect('memory')  # doctest: +SKIP
    >>> target = vd.connect('chroma', persist_directory='./backup')  # doctest: +SKIP
    >>> stats = vd.migrate_client(source, target)  # doctest: +SKIP
    """
    # Get collections to migrate
    if collection_names is None:
        collection_names = list(source_client.list_collections())

    overall_stats = {
        "collections_total": len(collection_names),
        "collections_migrated": 0,
        "collections_failed": 0,
        "total_documents": 0,
        "migrated_documents": 0,
        "failed_documents": 0,
        "errors": [],
    }

    for coll_name in collection_names:
        try:
            # Get source collection
            source_coll = source_client.get_collection(coll_name)

            # Create or get target collection
            target_coll, _ = _create_or_get_target(
                target_client, coll_name, source_coll, preserve_vectors=preserve_vectors
            )

            # Create progress callback for this collection
            coll_callback = None
            if progress_callback:
                coll_callback = lambda c, t: progress_callback(coll_name, c, t)

            # Migrate
            coll_stats = migrate_collection(
                source_coll,
                target_coll,
                batch_size=batch_size,
                preserve_vectors=preserve_vectors,
                progress_callback=coll_callback,
            )

            overall_stats["collections_migrated"] += 1
            overall_stats["total_documents"] += coll_stats["total"]
            overall_stats["migrated_documents"] += coll_stats["migrated"]
            overall_stats["failed_documents"] += coll_stats["failed"]
            overall_stats["errors"].extend(coll_stats["errors"])

        except Exception as e:
            overall_stats["collections_failed"] += 1
            overall_stats["errors"].append(
                f"Failed to migrate collection {coll_name}: {str(e)}"
            )

    return overall_stats


def copy_collection(
    source: tuple[str, str] | Collection,
    target: tuple[str, str, dict] | Collection,
    *,
    batch_size: int = 100,
    preserve_vectors: bool = True,
) -> dict[str, Any]:
    """
    Copy a collection with flexible source/target specification.

    Parameters
    ----------
    source : tuple or Collection
        Either a Collection object or (backend_name, collection_name) tuple
    target : tuple or Collection
        Either a Collection object or (backend_name, collection_name, config) tuple
    batch_size : int
        Batch size for copying
    preserve_vectors : bool
        Whether to preserve vectors

    Returns
    -------
    dict
        Migration statistics

    Examples
    --------
    >>> import vd
    >>> # Copy between backends
    >>> stats = vd.copy_collection(  # doctest: +SKIP
    ...     source=('memory', 'docs'),
    ...     target=('chroma', 'docs', {'persist_directory': './data'}),
    ... )
    """
    from vd import connect

    # Resolve source
    if isinstance(source, tuple):
        backend_name, coll_name = source
        client = connect(backend_name)
        source_coll = client.get_collection(coll_name)
    else:
        source_coll = source

    # Resolve target
    if isinstance(target, tuple):
        if len(target) == 3:
            backend_name, coll_name, config = target
        else:
            backend_name, coll_name = target
            config = {}
        client = connect(backend_name, **config)
        target_coll, _ = _create_or_get_target(
            client, coll_name, source_coll, preserve_vectors=preserve_vectors
        )
    else:
        target_coll = target

    return migrate_collection(
        source_coll,
        target_coll,
        batch_size=batch_size,
        preserve_vectors=preserve_vectors,
    )
