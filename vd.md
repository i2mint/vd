> built 2026-12-29 19:32 UTC from 055f6c2 (master) · vd 0.2.43. Details: build_info.json

# index.html.md

# vd

**One Pythonic interface to ~15 vector databases.** Store vectors, search them, filter by metadata, and switch between databases (memory, Chroma, Qdrant, pgvector, LanceDB, Pinecone, …) by changing one word.

For code that should not be tied to one framework’s store. If you already live inside LangChain or LlamaIndex, see [vd versus framework stores](https://github.com/i2mint/vd#vd-versus-framework-stores).

## Install

```bash
pip install vd                    # core (stdlib + pyyaml) and the memory backend
pip install "vd[chroma]"          # plus one backend's client
pip install "vd[embedded]"        # plus chroma, qdrant, faiss, lancedb, sqlite_vec, duckdb
pip install "vd[all-backends]"    # plus every backend client
```

Each backend’s client is an optional extra named after the backend. Keep the quotes: zsh treats `[...]` as a glob.

## Quick start

The whole surface is two `Mapping`s plus `search`:

```python
import vd

client = vd.connect("memory")  # switch DB = change this one word
col = client.create_collection("docs")
col["a"] = vd.Document(
    id="a", text="cats", vector=[0.1, 0.9, 0.0], metadata={"kind": "pet"}
)
col["b"] = vd.Document(
    id="b", text="pizza", vector=[0.9, 0.0, 0.1], metadata={"kind": "food"}
)

for hit in col.search([0.1, 0.8, 0.0], limit=2):
    print(hit["id"], round(hit["score"], 3))
# a 1.0
# b 0.123
```

*Still typing code with your own ten fingers? [Your artisanal corner is at the bottom](https://github.com/i2mint/vd#for-artisanal-hand-typed-contributions).*

## The mental model

`vd` stores and searches **vectors**. Turning text into vectors, *embedding*, is deliberately **external**: `vd` never embeds on its own. Hand it `Document`s that carry a `vector`, and search with a query vector.

For convenience, pass any `text -> vector` function as `embedder`, and raw text then works too:

```python
import vd


def embed(text):  # stand-in; use a real embedding model
    return [text.count(c) / (len(text) or 1) for c in "aeiou"]


col = vd.connect("memory", embedder=embed).create_collection("notes")
col["k1"] = "cats and kittens"  # embedded for you
col["k2"] = ("dogs and puppies", {"kind": "dog"})  # text + metadata
print([h["id"] for h in col.search("a kitten", limit=1)])
# ['k1']
```

Without an embedder, passing text raises `EmbeddingRequiredError`: loud, never a silent wrong-model embedding.

## The API

| Object                    | Is a                            | Plus                                                                                   |
|---------------------------|---------------------------------|----------------------------------------------------------------------------------------|
| `Client` (from `connect`) | `Mapping[str, Collection]`      | `create_collection`, `get_collection`, `delete_collection`, `get_or_create_collection` |
| `Collection`              | `MutableMapping[str, Document]` | `search(...)`                                                                          |
| `Document`                | dataclass                       | `id`, `text`, `vector`, `metadata`                                                     |
```python
import vd

col = vd.connect("memory").create_collection("api")
col["k"] = vd.Document(id="k", text="hello", vector=[1.0, 0.0], metadata={"year": 2024})
doc = col["k"]  # get
print("k" in col, len(col), list(col))  # membership, count, keys
# True 1 ['k']
del col["k"]  # delete
```

`search(query, *, limit=10, filter=None, egress=None)` yields dicts `{"id", "text", "score", "metadata"}` where `score` is higher-is-better. Transform results with an `egress` such as `vd.id_only`, `vd.id_and_score`, `vd.text_only`, `vd.id_text_score`, or your own function.

### Metadata filtering

One backend-agnostic, MongoDB-style filter language: `$eq $ne $gt $gte $lt $lte $in $nin $exists $and $or $not`.

```python
import vd

col = vd.connect("memory").create_collection("posts")
col["a"] = vd.Document(
    id="a", text="", vector=[1.0, 0.0], metadata={"year": 2023, "kind": "news"}
)
col["b"] = vd.Document(
    id="b", text="", vector=[0.9, 0.1], metadata={"year": 2019, "kind": "blog"}
)
hits = col.search(
    [1.0, 0.0], filter={"year": {"$gte": 2020}, "kind": {"$in": ["news", "blog"]}}
)
print([h["id"] for h in hits])
# ['a']
```

Each backend declares which operators it honors. An unsupported one raises `UnsupportedFilterError` instead of silently mis-filtering. Backends with rich native filtering (Qdrant, Chroma, Pinecone) translate the filter; the rest apply it client-side with the same semantics, fetching more candidates until `limit` of them match. They stop at 10,000 or so (16,384 on Milvus, 4,096 on sqlite-vec, never on FAISS) and warn that there may be more.

### Hybrid search

`vd.hybrid_search` fuses a vector search with a keyword (BM25) search using Reciprocal Rank Fusion, on any backend:

```python
import vd

col = vd.connect("memory").create_collection("hybrid")
col["a"] = vd.Document(id="a", text="error code E1234 in the parser", vector=[0.2, 0.8])
col["b"] = vd.Document(id="b", text="parser overview", vector=[0.9, 0.1])
hits = vd.hybrid_search(col, [0.9, 0.1], query_text="E1234", limit=2)
print([h["id"] for h in hits])
# ['a', 'b']
```

Weaviate, Elasticsearch, Redis and LanceDB run the keyword side on their own text index (`isinstance(col, vd.SupportsHybrid)`); other backends use a client-side BM25 scan.

### Async

```python
import asyncio
import vd


async def main():
    async with await vd.connect_async("memory") as client:
        col = await client.create_collection("docs", dimension=2)
        await col.set("a", vd.Document(id="a", text="x", vector=[1.0, 0.0]))
        return [h["id"] async for h in col.search([1.0, 0.0], limit=1)]


print(asyncio.run(main()))
# ['a']
```

Every backend works through a thread-pool wrapper. Backends listed by `vd.list_async_backends()` can return a native async client that does real non-blocking I/O: currently `lancedb` (embedded, over `lancedb.connect_async`), `qdrant` when connected to a server with `url=`, `chroma` when connected to a server with `host=` (over `chromadb.AsyncHttpClient`), `redis` (over `redis.asyncio`), `mongodb` (over `pymongo.AsyncMongoClient`), `elasticsearch` (over `AsyncElasticsearch`; needs `aiohttp`), `weaviate` (over `WeaviateAsyncClient`; needs a Weaviate server 1.32+) and `pinecone` (over `PineconeAsyncio`). Check `client.native_async`.

### Escape hatches

The facade never traps you. `client.client` is the raw backend client and `collection.native` is the raw backend collection. Both are supported, documented API for reaching backend-specific features.

## Choosing and setting up a backend

```python
import vd

vd.print_recommendation(
    corpus_size="medium",
    persistence=True,
    can_run_docker=True,
    cloud_ok=True,
    budget="free",
    needs_hybrid=False,
)
vd.print_backends_table()  # the whole landscape
vd.compare_backends(["chroma", "qdrant", "pgvector"])

vd.check_requirements("qdrant")  # diagnoses readiness and prints the next step
print(vd.setup_guide("qdrant"))  # pip / docker / env-var playbook
vd.install_command("qdrant")  # 'pip install "vd[qdrant]"'
```

`check_requirements` is deployment-aware. It checks the client library for embedded backends, whether a server answers for self-hosted ones, and the required environment variables for managed ones, and always ends with one concrete next action.

| Archetype                  | Backends                                                       |
|----------------------------|----------------------------------------------------------------|
| **Embedded** (pip-only)    | `memory`, `chroma`, `lancedb`, `sqlite_vec`, `duckdb`, `faiss` |
| **Server** (also embedded) | `qdrant`, `milvus`                                             |
| **Server**                 | `weaviate`, `redis`, `elasticsearch`, `pgvector`               |
| **Managed**                | `pinecone`, `mongodb` (Atlas), `turbopuffer`                   |

`vd.list_backends()` shows which adapters are installed and ready now.

## The toolkit

Beyond the facade, `vd` bundles the composite operations people actually do:

- **`vd.search`**: `multi_query_search`, `reciprocal_rank_fusion`, `hybrid_search`, `BM25Index`, `search_similar_to_document`, `deduplicate_results`. `BM25Index` is pure Python by default; `BM25Index(collection, engine="bm25s")` (the `vd[bm25s]` extra) precomputes the scores with [bm25s](https://github.com/xhluca/bm25s) and answers queries with common words hundreds of times faster past ~10k documents, with the same scores and ranking (`k1`/`b` then fixed at build time).
- **`vd.io`**: `export_collection` / `import_collection` (JSONL, JSON, directory).
- **`vd.migration`**: `migrate_collection`, `migrate_client`, `copy_collection` to move data between any two backends.
- **`vd.analytics`**: `collection_stats`, `find_duplicates`, `find_outliers`, `validate_collection`.
- **`vd.health`**: `health_check_backend`, `benchmark_search`.
- **`vd.text`**: convenience text cleaning and chunking.
- **`vd.TimeIndexedCollection`**: a time-windowed wrapper over any collection.
- **CLI**: `vd backends`, `vd install`, `vd export`, `vd import`, `vd migrate`, …

## vd versus framework stores

LlamaIndex, LangChain and Haystack wrap many more vector stores than vd’s 15, and if your application lives inside one of those frameworks, its stores are the natural choice. They are built as plug-in points for the framework’s retrieval pipeline rather than as a portable storage interface, and it shows in what their base classes guarantee (as of 2026-11-22):

- LangChain’s `VectorStore` (langchain-core 1.8.4) requires only `similarity_search` and `from_texts`; `get_by_ids` is optional, there is no listing or length, and `filter` is passed through in each store’s own syntax.
- LlamaIndex’s `BasePydanticVectorStore` (llama-index-core 0.14.26) requires `add`, `delete` and `query`; `get_nodes`, which you need to read back or export a store, is optional. Its typed `MetadataFilters` is the most portable filter model of the three.
- Haystack’s [metadata filtering docs](https://docs.haystack.deepset.ai/docs/metadata-filtering) define one filter syntax but note that the available operators “may vary depending on the specific Document Store integration”.

We ran the same ten filters through LlamaIndex on three stores. Its in-memory store got all ten right; its Chroma adapter raised on four it does not support, which is the right behaviour; on Qdrant local mode one filter (`TEXT_MATCH`) returned no rows instead of two, with only a warning. The same documents also could not be added unchanged to all three (Chroma rejects list-valued metadata, Qdrant non-UUID ids).

vd’s design answers those points: every backend is the same `Mapping`, so listing, export and `migrate_collection` work on all of them; each backend declares its filter operators and an unsupported one raises `UnsupportedFilterError`; string ids work everywhere. The test script and the full comparison are in [i2mint/vd#48](https://github.com/i2mint/vd/issues/48).

## For AI agents

**Skills.** `vd` ships agent skills in [`vd/data/skills/`](https://github.com/i2mint/vd/tree/master/vd/data/skills/). They install into any agent host with [`gh skill`](https://cli.github.com/manual/gh_skill):

```bash
gh skill install i2mint/vd vd-quickstart --agent claude-code
gh skill install i2mint/vd vd-backend-choose
gh skill install i2mint/vd vd-setup-backend
gh skill install i2mint/vd vd-ingest
gh skill install i2mint/vd vd-search
gh skill install i2mint/vd vd-ops
gh skill install i2mint/vd vd-add-backend
```

They also ship inside the wheel, so after `pip install vd` you can link them without GitHub:

```bash
mkdir -p ~/.claude/skills
ln -s "$(python -c 'import vd; print(vd.skills_dir())')"/vd-* ~/.claude/skills/
```

| Skill               | Use it when…                                                                   |
|---------------------|--------------------------------------------------------------------------------|
| `vd-quickstart`     | doing basic vector search: connect, create a collection, add docs, query       |
| `vd-backend-choose` | picking a vector DB and weighing trade-offs                                    |
| `vd-setup-backend`  | installing, starting and verifying a backend (pip, Docker, API keys)           |
| `vd-ingest`         | loading documents: cleaning, chunking, metadata, bulk insert                   |
| `vd-search`         | filters, hybrid (keyword + vector) search, multi-query, RRF, similar-to, dedup |
| `vd-ops`            | export/import, migration, stats, integrity, health checks, benchmarks          |
| `vd-add-backend`    | (developer) implementing or reviewing a backend adapter                        |

**Project instructions** for coding agents working *on* `vd` live in [`.claude/CLAUDE.md`](https://github.com/i2mint/vd/blob/master/.claude/CLAUDE.md): architecture, test commands, conventions and the refactor roadmap.

**What an agent can do with `vd`:** recommend and set up a vector database for a user, index their documents, run filtered or hybrid searches, and move a collection between databases. The quick start above is the whole surface.

## For artisanal, hand-typed contributions

Welcome, fellow keyboard enthusiast. Here is what the sections above don’t already cover.

**Dev setup and tests.**

```bash
git clone https://github.com/i2mint/vd && cd vd
uv venv .venv && . .venv/bin/activate
uv pip install -e ".[test,dev]"
python -m pytest --doctest-modules -o doctest_optionflags='ELLIPSIS IGNORE_EXCEPTION_DETAIL'
```

That is what CI runs (CI also installs the `ci-backends` extra); package doctests are included. The backend-parametrized suites skip server backends that aren’t running. Every server backend except turbopuffer runs locally without an account, Pinecone and MongoDB Atlas included, through their official emulators:

```bash
DOCKERHUB_MIRROR=mirror.gcr.io docker compose -f tests/docker-compose.yml up -d
uv pip install -e ".[test,dev,pgvector,redis,elasticsearch,weaviate,mongodb,milvus,pinecone]" "pinecone<10"
python -m pytest
```

See [`tests/README.md`](https://github.com/i2mint/vd/blob/master/tests/README.md) for connection settings and caveats.

**Design rationale.**

- **Embedding is external.** The core operates on vectors; an `embedder` is an injected, optional convenience, never a hard dependency.
- **Two mappings.** A `Client` is a `Mapping` of collections; a `Collection` is a `MutableMapping` of documents plus `search`. Idiomatic, minimal, familiar.
- **Thin adapters.** `AbstractClient` / `AbstractCollection` implement everything users see; a backend supplies a handful of raw primitives. Adding a backend is about 150 lines, and the `vd-add-backend` skill walks through it.
- **Capabilities, not a fat base.** Optional features (`SupportsBatch`, `SupportsHybrid`, `SupportsNativeAsync`) are `@runtime_checkable` protocols you feature-discover.

The longer design notes are in [`misc/docs/vd_design_notes.md`](https://github.com/i2mint/vd/blob/master/misc/docs/vd_design_notes.md), and the backend-selection research report is in [`misc/docs/`](https://github.com/i2mint/vd/tree/master/misc/docs/).

**Contributing.** Open an issue or a pull request at [github.com/i2mint/vd](https://github.com/i2mint/vd/issues). Releases are automated: merging to `master` bumps the version and publishes to PyPI.

## License

MIT


# api.html.md

# API reference

| [`vd`](_autosummary/vd.html.md#module-vd)   | `vd` — one Pythonic interface to every vector database.   |
|-----------------------------------------------------------------|-----------------------------------------------------------|


# _autosummary/vd.html.md

# vd

`vd` — one Pythonic interface to every vector database.

`vd` is a **facade over vector databases**. Its purpose is to let you operate
on any vectorDB, and switch between them with a one-argument change, while
keeping each backend’s particular power one escape hatch away. It does three
things:

1. **Choose** — [`recommend_backend()`](_autosummary/vd.html.md#vd.recommend_backend), [`print_backends_table()`](_autosummary/vd.html.md#vd.print_backends_table) and the
   provider registry help you (or an AI agent) pick the right backend.
2. **Set up** — [`check_requirements()`](_autosummary/vd.html.md#vd.check_requirements) and [`setup_guide()`](_autosummary/vd.html.md#vd.setup_guide) diagnose and
   walk you through installing and starting a backend.
3. **Operate** — [`connect()`](_autosummary/vd.html.md#vd.connect) returns a uniform client; collections behave
   as `MutableMapping` of [`Document`](_autosummary/vd.html.md#vd.Document) plus a [`search()`](_autosummary/vd.search.html.md#module-vd.search) method.

## Quick start

```pycon
>>> import vd
>>> client = vd.connect('memory')          # switch DB = change this one word
>>> col = client.create_collection('docs')
>>> col['a'] = vd.Document(id='a', text='cats', vector=[1.0, 0.0])
>>> col['b'] = vd.Document(id='b', text='dogs', vector=[0.0, 1.0])
>>> [hit['id'] for hit in col.search([0.9, 0.1], limit=1)]
['a']
```

## Embedding is external

`vd` stores and searches *vectors*. Turning text into vectors is another
package’s job (e.g. `ef`). Pass an `embedder` to [`connect()`](_autosummary/vd.html.md#vd.connect) only for
the *convenience* of writing/searching raw text; otherwise pass
[`Document`](_autosummary/vd.html.md#vd.Document) objects carrying vectors, and pre-computed query vectors.

### Functions

| [`skills_dir`](_autosummary/vd.html.md#vd.skills_dir)()                                       | Return the path to the bundled AI-agent skills directory.                                                                                                                             |
|-----------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`connect`](_autosummary/vd.html.md#vd.connect)(backend, \*[, embedder])                   | Connect to a vector database backend and return its [`Client`](_autosummary/vd.base.html.md#vd.base.Client).                                                           |
| [`register_backend`](_autosummary/vd.html.md#vd.register_backend)(name)                             | Class decorator: register an adapter [`Client`](_autosummary/vd.base.html.md#vd.base.Client) under `name`.                                                             |
| [`connect_async`](_autosummary/vd.html.md#vd.connect_async)(backend, \*[, native])               | Async sibling of [`vd.connect()`](_autosummary/vd.html.md#vd.connect).                                                                                                       |
| [`hybrid_search_async`](_autosummary/vd.html.md#vd.hybrid_search_async)(collection, query, \*[, ...])  | Async sibling of [`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search).                                                                                                 |
| [`register_async_backend`](_autosummary/vd.html.md#vd.register_async_backend)(name[, factory])            | Register a native async client factory for backend `name`.                                                                                                                            |
| [`list_async_backends`](_autosummary/vd.html.md#vd.list_async_backends)()                              | Return the names of backends with a registered native async client.                                                                                                                   |
| [`matches_filter`](_autosummary/vd.html.md#vd.matches_filter)(metadata, filter)                   | Return `True` if `metadata` satisfies the MongoDB-style `filter`.                                                                                                                     |
| [`validate_filter`](_autosummary/vd.html.md#vd.validate_filter)(filter, \*[, supported])           | Walk `filter` and raise [`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError) on any operator that is unknown or not in `supported`. |
| [`list_backends`](_autosummary/vd.html.md#vd.list_backends)()                                    | Return the names of all backends with a registered (importable) adapter.                                                                                                              |
| [`list_available_backends`](_autosummary/vd.html.md#vd.list_available_backends)()                          | Return providers `vd` can [`connect()`](_autosummary/vd.html.md#vd.connect) *right now*.                                                                                     |
| [`list_all_backends`](_autosummary/vd.html.md#vd.list_all_backends)()                                | Return every provider with live `installed` / `has_adapter` flags added.                                                                                                              |
| [`print_backends_table`](_autosummary/vd.html.md#vd.print_backends_table)()                             | Print every known vector database, grouped by deployment archetype.                                                                                                                   |
| [`providers`](_autosummary/vd.html.md#vd.providers)()                                        | Return the full provider registry as `{name: metadata}`.                                                                                                                              |
| [`provider`](_autosummary/vd.html.md#vd.provider)(name)                                     | Return one provider's metadata, or `None` if `name` is unknown.                                                                                                                       |
| [`get_backend_info`](_autosummary/vd.html.md#vd.get_backend_info)(name)                             | Return one provider's metadata with `installed`/`has_adapter` flags.                                                                                                                  |
| [`get_backend_characteristics`](_autosummary/vd.html.md#vd.get_backend_characteristics)()                      | Return a compact `{name: characteristics}` map for comparison tooling.                                                                                                                |
| [`get_install_instructions`](_autosummary/vd.html.md#vd.get_install_instructions)(name)                     | Return a human-readable setup blurb for one provider.                                                                                                                                 |
| [`install_command`](_autosummary/vd.html.md#vd.install_command)(name)                              | Return the `pip install` command that makes `name` usable.                                                                                                                            |
| [`compare_backends`](_autosummary/vd.html.md#vd.compare_backends)(names, \*[, characteristics])     | Return a `{name: {characteristic: value}}` table for the given providers.                                                                                                             |
| [`print_comparison`](_autosummary/vd.html.md#vd.print_comparison)(names)                            | Print a side-by-side comparison table of the given providers.                                                                                                                         |
| [`recommend_backend`](_autosummary/vd.html.md#vd.recommend_backend)(\*[, corpus_size, ...])          | Recommend a vector database from a few yes/no facts about the situation.                                                                                                              |
| [`print_recommendation`](_autosummary/vd.html.md#vd.print_recommendation)(\*\*kwargs)                   | Run [`recommend_backend()`](_autosummary/vd.html.md#vd.recommend_backend) and print the recommendation readably.                                                                       |
| [`check_requirements`](_autosummary/vd.html.md#vd.check_requirements)(backend, \*[, verbose])         | Diagnose whether `backend` is ready to use, and say what to do if not.                                                                                                                |
| [`setup_guide`](_autosummary/vd.html.md#vd.setup_guide)(backend)                               | Return a full, copy-pasteable setup playbook for `backend`.                                                                                                                           |
| [`install_backend`](_autosummary/vd.html.md#vd.install_backend)(backend, \*[, run])                | Return (and optionally run) the `pip install` command for `backend`.                                                                                                                  |
| [`text_only`](_autosummary/vd.html.md#vd.text_only)(result)                                  | Egress: keep only the text.                                                                                                                                                           |
| [`id_only`](_autosummary/vd.html.md#vd.id_only)(result)                                    | Egress: keep only the document id.                                                                                                                                                    |
| [`id_and_score`](_autosummary/vd.html.md#vd.id_and_score)(result)                               | Egress: keep `(id, score)`.                                                                                                                                                           |
| [`id_text_score`](_autosummary/vd.html.md#vd.id_text_score)(result)                              | Egress: keep `(id, text, score)`.                                                                                                                                                     |
| [`cosine_similarity`](_autosummary/vd.html.md#vd.cosine_similarity)(vec1, vec2)                      | Cosine similarity of two vectors (1.0 identical, 0.0 orthogonal).                                                                                                                     |
| [`euclidean_distance`](_autosummary/vd.html.md#vd.euclidean_distance)(vec1, vec2)                     | Euclidean (L2) distance between two vectors.                                                                                                                                          |
| [`normalize_document_input`](_autosummary/vd.html.md#vd.normalize_document_input)(doc_input, \*[, auto_id]) | Normalize a flexible document input to a [`Document`](_autosummary/vd.base.html.md#vd.base.Document).                                                                  |
| [`export_collection`](_autosummary/vd.html.md#vd.export_collection)(collection, output_path, \*)     | Export a collection to a file in the specified format.                                                                                                                                |
| [`import_collection`](_autosummary/vd.html.md#vd.import_collection)(collection, input_path, \*)      | Import documents into a collection from a file.                                                                                                                                       |
| [`export_to_jsonl`](_autosummary/vd.html.md#vd.export_to_jsonl)(collection, output_path, \*)       | Export a collection to JSONL (JSON Lines) format.                                                                                                                                     |
| [`import_from_jsonl`](_autosummary/vd.html.md#vd.import_from_jsonl)(collection, input_path, \*)      | Import documents from JSONL format into a collection.                                                                                                                                 |
| [`export_to_json`](_autosummary/vd.html.md#vd.export_to_json)(collection, output_path, \*[, ...]) | Export a collection to JSON format.                                                                                                                                                   |
| [`import_from_json`](_autosummary/vd.html.md#vd.import_from_json)(collection, input_path, \*)       | Import documents from JSON format into a collection.                                                                                                                                  |
| [`export_to_directory`](_autosummary/vd.html.md#vd.export_to_directory)(collection, output_dir, \*)    | Export collection as a directory with one JSON file per document.                                                                                                                     |
| [`import_from_directory`](_autosummary/vd.html.md#vd.import_from_directory)(collection, input_dir, \*)   | Import documents from a directory of JSON files.                                                                                                                                      |
| [`migrate_collection`](_autosummary/vd.html.md#vd.migrate_collection)(source_collection, ...[, ...])  | Migrate a collection from one backend to another.                                                                                                                                     |
| [`migrate_client`](_autosummary/vd.html.md#vd.migrate_client)(source_client, target_client, \*)   | Migrate all (or selected) collections from one client to another.                                                                                                                     |
| [`copy_collection`](_autosummary/vd.html.md#vd.copy_collection)(source, target, \*[, ...])         | Copy a collection with flexible source/target specification.                                                                                                                          |
| [`collection_stats`](_autosummary/vd.html.md#vd.collection_stats)(collection)                       | Compute comprehensive statistics for a collection.                                                                                                                                    |
| [`metadata_distribution`](_autosummary/vd.html.md#vd.metadata_distribution)(collection, field, \*)       | Get the distribution of values for a metadata field.                                                                                                                                  |
| [`find_duplicates`](_autosummary/vd.html.md#vd.find_duplicates)(collection, \*[, threshold, ...])  | Find near-duplicate documents in a collection.                                                                                                                                        |
| [`find_outliers`](_autosummary/vd.html.md#vd.find_outliers)(collection, \*[, n_neighbors, ...])  | Find outlier documents (those dissimilar to their neighbors).                                                                                                                         |
| [`sample_collection`](_autosummary/vd.html.md#vd.sample_collection)(collection, n, \*[, ...])        | Sample document IDs from a collection.                                                                                                                                                |
| [`validate_collection`](_autosummary/vd.html.md#vd.validate_collection)(collection)                    | Validate collection integrity and identify issues.                                                                                                                                    |
| [`chunk_text`](_autosummary/vd.html.md#vd.chunk_text)(text[, chunk_size, overlap, ...])       | Chunk text into smaller pieces.                                                                                                                                                       |
| [`chunk_documents`](_autosummary/vd.html.md#vd.chunk_documents)(documents[, chunk_size, ...])      | Chunk multiple documents while preserving metadata.                                                                                                                                   |
| [`clean_text`](_autosummary/vd.html.md#vd.clean_text)(text, \*[, lowercase, ...])             | Clean and normalize text.                                                                                                                                                             |
| [`normalize_whitespace`](_autosummary/vd.html.md#vd.normalize_whitespace)(text)                         | Normalize whitespace in text.                                                                                                                                                         |
| [`truncate_text`](_autosummary/vd.html.md#vd.truncate_text)(text, max_length, \*[, suffix])      | Truncate text to maximum length.                                                                                                                                                      |
| [`extract_metadata`](_autosummary/vd.html.md#vd.extract_metadata)(text, \*[, extract_title, ...])   | Extract metadata from text.                                                                                                                                                           |
| [`health_check_backend`](_autosummary/vd.html.md#vd.health_check_backend)(backend_name, \*\*config)     | Check if a backend is healthy and accessible.                                                                                                                                         |
| [`health_check_collection`](_autosummary/vd.html.md#vd.health_check_collection)(collection)                | Check collection health and compute basic stats.                                                                                                                                      |
| [`benchmark_search`](_autosummary/vd.html.md#vd.benchmark_search)(collection, query, \*[, ...])     | Benchmark search performance on a collection.                                                                                                                                         |
| [`benchmark_insert`](_autosummary/vd.html.md#vd.benchmark_insert)(collection[, n_documents, ...])   | Benchmark document insertion performance.                                                                                                                                             |
| [`multi_query_search`](_autosummary/vd.html.md#vd.multi_query_search)(collection, queries, \*[, ...]) | Search with multiple queries and combine results.                                                                                                                                     |
| [`search_similar_to_document`](_autosummary/vd.html.md#vd.search_similar_to_document)(collection, doc_id, \*) | Find documents similar to a specific document.                                                                                                                                        |
| [`reciprocal_rank_fusion`](_autosummary/vd.html.md#vd.reciprocal_rank_fusion)(result_lists, \*[, k])      | Combine multiple result lists using Reciprocal Rank Fusion.                                                                                                                           |
| [`deduplicate_results`](_autosummary/vd.html.md#vd.deduplicate_results)(results, \*[, key, keep])      | Remove duplicate results.                                                                                                                                                             |
| [`hybrid_search`](_autosummary/vd.html.md#vd.hybrid_search)(collection, query, \*[, ...])        | Hybrid (dense + lexical) search that works on any vd Collection.                                                                                                                      |
| [`bm25_lexical_search`](_autosummary/vd.html.md#vd.bm25_lexical_search)(collection, query_text, \*)    | Brute-force BM25 lexical search over a vd collection's stored `text`.                                                                                                                 |
| [`load_config`](_autosummary/vd.html.md#vd.load_config)([path, format])                        | Load configuration from a file.                                                                                                                                                       |
| [`save_config`](_autosummary/vd.html.md#vd.save_config)(config, path, \*[, format])            | Save configuration to a file.                                                                                                                                                         |
| [`connect_from_config`](_autosummary/vd.html.md#vd.connect_from_config)([path, profile, ...])          | Connect to a backend using configuration from a file.                                                                                                                                 |
| [`create_example_config`](_autosummary/vd.html.md#vd.create_example_config)([format])                    | Generate an example configuration file content.                                                                                                                                       |
| [`count_docs`](_autosummary/vd.html.md#vd.count_docs)(docs)                                   | `len` reducer that also handles generator inputs.                                                                                                                                     |
| [`mean_vector`](_autosummary/vd.html.md#vd.mean_vector)(docs)                                  | Element-wise mean of document embeddings.                                                                                                                                             |
| [`parse_window`](_autosummary/vd.html.md#vd.parse_window)(window)                               | Parse a window spec into a `timedelta`.                                                                                                                                               |
| [`to_datetime`](_autosummary/vd.html.md#vd.to_datetime)(ts)                                    | Coerce a timestamp-like value into a tz-aware UTC `datetime`.                                                                                                                         |
| [`to_iso`](_autosummary/vd.html.md#vd.to_iso)(ts)                                         | ISO-8601 (UTC) string suitable for cross-backend metadata storage.                                                                                                                    |

### Classes

| [`Document`](_autosummary/vd.html.md#vd.Document)(id[, text, vector, metadata])             | The unit stored in a [`Collection`](_autosummary/vd.html.md#vd.Collection).                                                                                                                                                                                                        |
|-----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`Client`](_autosummary/vd.html.md#vd.Client)(\*args, \*\*kwargs)                         | A live connection to one backend: `Mapping[str, Collection]`.                                                                                                                                                                                                                            |
| [`Collection`](_autosummary/vd.html.md#vd.Collection)(\*args, \*\*kwargs)                     | A collection of documents: `MutableMapping[str, Document]` + `search`.                                                                                                                                                                                                                   |
| [`AbstractClient`](_autosummary/vd.html.md#vd.AbstractClient)(\*[, embedder])                     | Base class implementing the [`Client`](_autosummary/vd.html.md#vd.Client) contract for adapters.                                                                                                                                                                               |
| [`AbstractCollection`](_autosummary/vd.html.md#vd.AbstractCollection)()                               | Base class implementing the [`Collection`](_autosummary/vd.html.md#vd.Collection) contract for adapters.                                                                                                                                                                           |
| [`SupportsBatch`](_autosummary/vd.html.md#vd.SupportsBatch)(\*args, \*\*kwargs)                  | A collection that supports efficient batch insertion.                                                                                                                                                                                                                                    |
| [`SupportsHybrid`](_autosummary/vd.html.md#vd.SupportsHybrid)(\*args, \*\*kwargs)                 | A collection that supports native hybrid (dense + lexical) search.                                                                                                                                                                                                                       |
| [`SupportsNativeAsync`](_autosummary/vd.html.md#vd.SupportsNativeAsync)(\*args, \*\*kwargs)            | Marker protocol set on async clients/collections that use a backend's native async SDK rather than the universal [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread) wrapper.                                                                 |
| [`AsyncClient`](_autosummary/vd.html.md#vd.AsyncClient)(\*args, \*\*kwargs)                    | The async sibling of [`Client`](_autosummary/vd.html.md#vd.Client).                                                                                                                                                                                                            |
| [`AsyncCollection`](_autosummary/vd.html.md#vd.AsyncCollection)(\*args, \*\*kwargs)                | The async sibling of [`Collection`](_autosummary/vd.html.md#vd.Collection).                                                                                                                                                                                                        |
| [`AsyncClientWrapper`](_autosummary/vd.html.md#vd.AsyncClientWrapper)(sync_client)                    | Adapt a sync [`Client`](_autosummary/vd.html.md#vd.Client) to the [`AsyncClient`](_autosummary/vd.html.md#vd.AsyncClient) contract by dispatching every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread).         |
| [`AsyncCollectionWrapper`](_autosummary/vd.html.md#vd.AsyncCollectionWrapper)(sync_collection)            | Adapt a sync [`Collection`](_autosummary/vd.html.md#vd.Collection) to the [`AsyncCollection`](_autosummary/vd.html.md#vd.AsyncCollection) contract by dispatching every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread). |
| [`AsyncAbstractClient`](_autosummary/vd.html.md#vd.AsyncAbstractClient)(\*[, embedder])                | Base class for **native** async clients (the async sibling of [`vd.AbstractClient`](_autosummary/vd.html.md#vd.AbstractClient)).                                                                                                                                                       |
| [`AsyncAbstractCollection`](_autosummary/vd.html.md#vd.AsyncAbstractCollection)()                          | Base class for **native** async collections (the async sibling of [`vd.AbstractCollection`](_autosummary/vd.html.md#vd.AbstractCollection)).                                                                                                                                               |
| [`BM25Index`](_autosummary/vd.html.md#vd.BM25Index)(collection, \*[, filter, tokenize, ...]) | A reusable Okapi BM25 index over a vd collection's stored `text`.                                                                                                                                                                                                                        |
| [`TimeIndexedCollection`](_autosummary/vd.html.md#vd.TimeIndexedCollection)(collection, \*[, ...])       | Time-indexed wrapper over any vd `Collection`.                                                                                                                                                                                                                                           |
| [`WindowSlice`](_autosummary/vd.html.md#vd.WindowSlice)(start, end)                            | A time window: `[start, end)`.                                                                                                                                                                                                                                                           |

### Exceptions

| [`VdError`](_autosummary/vd.html.md#vd.VdError)                    | Base class for every error `vd` raises on its own behalf.              |
|-----------------------------------------------------------------------------|------------------------------------------------------------------------|
| [`StaticIndexError`](_autosummary/vd.html.md#vd.StaticIndexError)           | Raised on a write to a static (immutable) index.                       |
| [`UnsupportedFilterError`](_autosummary/vd.html.md#vd.UnsupportedFilterError)     | Raised when a metadata filter uses an operator a backend cannot honor. |
| [`UnsupportedCapabilityError`](_autosummary/vd.html.md#vd.UnsupportedCapabilityError) | Raised when an operation needs a capability the backend lacks.         |
| [`EmbeddingRequiredError`](_autosummary/vd.html.md#vd.EmbeddingRequiredError)     | Raised when text is given but no embedder is configured.               |
| [`BackendNotInstalledError`](_autosummary/vd.html.md#vd.BackendNotInstalledError)   | Raised when a known backend's Python package is not installed.         |

### *class* vd.AbstractClient(`*`, embedder=None, \*\*config)

Bases: [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)

Base class implementing the [`Client`](_autosummary/vd.html.md#vd.Client) contract for adapters.

A [`Client`](_autosummary/vd.html.md#vd.Client) is a `Mapping[str, Collection]`. A backend subclasses
this and implements [`create_collection()`](_autosummary/vd.html.md#vd.AbstractClient.create_collection), [`get_collection()`](_autosummary/vd.html.md#vd.AbstractClient.get_collection),
[`delete_collection()`](_autosummary/vd.html.md#vd.AbstractClient.delete_collection), and [`list_collections()`](_autosummary/vd.html.md#vd.AbstractClient.list_collections); the mapping
behavior, the [`get_or_create_collection()`](_autosummary/vd.html.md#vd.AbstractClient.get_or_create_collection) convenience, the `client`
escape hatch, and context-manager support come for free.

* **Parameters:**
  * **embedder** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – A `text -> vector` function. Passed to every collection so text
    inputs are accepted as a convenience. `None` (the default) makes the
    client vector-only.
  * **\*\*config** – Backend-specific connection configuration.

#### backend_name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= ''*

The registry name of this backend (e.g. `"chroma"`). Adapters set it.

#### *property* client *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The raw backend client — a supported, documented escape hatch.

Drop to it for backend-specific operations the facade does not expose.
Returns `None` for backends with no external client object (e.g. the
in-memory backend).

#### close()

Release backend resources. Default no-op; adapters override as needed.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod* create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Collection name.
  * **dimension** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Vector dimension. May be `None` for backends that can infer it
    from the first written vector; required up front by backends that
    cannot.
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric: `"cosine"`, `"dot"`, or `"l2"`.
  * **\*\*index_config** – Backend-specific index tuning (HNSW `M`/`ef`, IVF `nlist`, …).
    Documented per adapter; never abstracted into a common enum.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If a collection of that name already exists.
* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### *abstractmethod* delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod* get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### get_or_create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Return the collection `name`, creating it if it does not exist.

The common idiom that every consumer otherwise re-implements as a
`try get_collection / except KeyError: create_collection`.

* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### *abstractmethod* list_collections()

Iterate collection names.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### *class* vd.AbstractCollection

Bases: `_CollectionPolicy`, [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

Base class implementing the [`Collection`](_autosummary/vd.html.md#vd.Collection) contract for adapters.

A backend subclasses this and implements the *raw primitives* below;
everything users see is provided here, once, uniformly:

- flexible `__setitem__` inputs (text / tuple / [`Document`](_autosummary/vd.html.md#vd.Document)),
- optional text embedding when a `Document` arrives without a vector,
- text-query embedding in [`search()`](_autosummary/vd.search.html.md#module-vd.search),
- central filter validation against [`supported_filter_operators`](_autosummary/vd.html.md#vd.AbstractCollection.supported_filter_operators),
- `egress` result transforms,
- batch helpers ([`add_documents()`](_autosummary/vd.html.md#vd.AbstractCollection.add_documents), [`upsert()`](_autosummary/vd.html.md#vd.AbstractCollection.upsert)),
- eager dimension-mismatch detection.

## Subclass responsibilities (raw primitives)

`_write(doc)`
: Upsert one document. Its `vector` is guaranteed non-`None` and
  dimension-checked.

`_read(key) -> Document`
: Fetch one document; raise `KeyError` if absent.

`_drop(key)`
: Delete one document; raise `KeyError` if absent.

`_keys() -> Iterator[str]`
: Iterate document ids.

`_count() -> int`
: Number of documents.

`_query(vector, *, limit, filter, **kwargs) -> Iterable[SearchResult]`
: Raw nearest-neighbor search. `filter` is the canonical AST — the
  adapter translates it. Each result is a dict with at least `id`,
  `text`, `score`, `metadata`.

## Optional overrides

`_write_many(docs)`
: Efficient bulk upsert. Defaults to a loop over `_write`.

`native` (property)
: The raw backend collection handle (escape hatch).

#### add_documents(documents, `*`, batch_size=100)

Add many documents, embedding and writing them in batches.

Each item may be a string, a `(text, ...)` tuple, or a
[`Document`](_autosummary/vd.html.md#vd.Document) (see `DocumentInput`). Items without an `id`
get a deterministic auto-generated one.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* native *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The raw backend collection handle — a supported, documented escape hatch.

Use it to reach backend-specific features the facade does not expose,
rather than circumventing `vd`. Returns `None` if the adapter has
no distinct native object.

#### search(query, `*`, limit=10, filter=None, egress=None, \*\*kwargs)

Return the `limit` documents most similar to `query`.

* **Parameters:**
  * **query** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – Query text (embedded via the client’s `embedder`) or a
    pre-computed query vector.
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Maximum number of results.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Metadata filter in the canonical `vd` dialect (see
    [`vd.filters`](_autosummary/vd.filters.html.md#module-vd.filters)). Validated against this backend’s
    [`supported_filter_operators`](_autosummary/vd.html.md#vd.AbstractCollection.supported_filter_operators) before the query runs, so an
    unsupported operator fails with a clear [`UnsupportedFilterError`](_autosummary/vd.html.md#vd.UnsupportedFilterError).
  * **egress** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Transform applied to each result dict before it is yielded.
  * **\*\*kwargs** – Backend-specific search options, passed through to `_query`.
* **Yields:**
  *dict* – `{"id", "text", "score", "metadata"}` — or whatever `egress`
  returns. `score` is a higher-is-better, per-metric canonical
  similarity (see the “Score semantics” table at the top of
  [`vd.base`](_autosummary/vd.base.html.md#module-vd.base)): cosine in `[-1, 1]`, dot in `(-inf, +inf)`,
  l2 squashed to `(0, 1]`. Adapters whose backend returns a
  native combined-ranking score on a different scale (e.g.
  Elasticsearch, Atlas, Pinecone) document the deviation in
  their own docstring.
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

#### supported_filter_operators *: [frozenset](https://docs.python.org/3/builtins/stdtypes.html#frozenset)* *= frozenset({'$and', '$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$not', '$or', '$regex', '$startswith'})*

the full language.
Adapters narrow this; [`search()`](_autosummary/vd.search.html.md#module-vd.search) validates against it.

* **Type:**
  Filter operators this backend can honor. Default

#### upsert(document)

Insert or replace `document` (equivalent to `self[doc.id] = doc`).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* vd.AsyncAbstractClient(`*`, embedder=None, \*\*config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Base class for **native** async clients (the async sibling of
[`vd.AbstractClient`](_autosummary/vd.html.md#vd.AbstractClient)).

A backend implements [`create_collection()`](_autosummary/vd.html.md#vd.AsyncAbstractClient.create_collection), [`get_collection()`](_autosummary/vd.html.md#vd.AsyncAbstractClient.get_collection),
[`delete_collection()`](_autosummary/vd.html.md#vd.AsyncAbstractClient.delete_collection) and [`list_collections()`](_autosummary/vd.html.md#vd.AsyncAbstractClient.list_collections) as coroutines /
async generators; [`get_or_create_collection()`](_autosummary/vd.html.md#vd.AsyncAbstractClient.get_or_create_collection), the `client` escape
hatch, [`close()`](_autosummary/vd.html.md#vd.AsyncAbstractClient.close) and `async with` support come for free. Register
the class with [`register_async_backend()`](_autosummary/vd.html.md#vd.register_async_backend) so [`connect_async()`](_autosummary/vd.html.md#vd.connect_async)
returns it.

* **Parameters:**
  * **embedder** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – A `text -> vector` function handed to every collection.
  * **\*\*config** – Backend-specific connection configuration.

#### backend_name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= ''*

The registry name of this backend (set by [`register_async_backend()`](_autosummary/vd.html.md#vd.register_async_backend)).

#### *property* client *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The raw async backend client — a supported, documented escape hatch.

#### *async* close()

Release backend resources (closes the raw client if it can).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod async* create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection; raise `ValueError` if it exists.

* **Return type:**
  [`AsyncAbstractCollection`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection)

#### *abstractmethod async* delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod async* get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`AsyncAbstractCollection`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection)

#### *async* get_or_create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Return collection `name`, creating it if missing.

* **Return type:**
  [`AsyncAbstractCollection`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection)

#### *abstractmethod* list_collections()

Async-iterate collection names.

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### native_async *: [bool](https://docs.python.org/3/builtins/functions.html#bool)* *= True*

Real non-blocking I/O through the backend’s async SDK.

### *class* vd.AsyncAbstractCollection

Bases: `_CollectionPolicy`

Base class for **native** async collections (the async sibling of
[`vd.AbstractCollection`](_autosummary/vd.html.md#vd.AbstractCollection)).

A backend subclasses this and implements `async` raw primitives; the
user-facing [`AsyncCollection`](_autosummary/vd.html.md#vd.AsyncCollection) surface is provided here, with
the same input coercion, embedding, dimension checks, filter validation
and `egress` handling as the sync base (both share one policy mixin).

## Subclass responsibilities (async raw primitives)

`async _write_many(docs)`
: Upsert documents; each `vector` is set and dimension-checked.

`async _read(key) -> Document`
: Fetch one document; raise `KeyError` if absent.

`async _drop(key)`
: Delete one document; raise `KeyError` if absent.

`_keys() -> AsyncIterator[str]`
: An async generator of document ids.

`async _count() -> int`
: Number of documents.

`async _query(vector, *, limit, filter, **kwargs) -> list[SearchResult]`
: Raw nearest-neighbor search; `filter` is the canonical AST.

#### *async* add_documents(documents, `*`, batch_size=100)

Batch upsert — mirrors [`vd.AbstractCollection.add_documents()`](_autosummary/vd.html.md#vd.AbstractCollection.add_documents).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* count()

Return the number of documents.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### *async* delete(key)

Delete a document; raises `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* get(key)

Fetch one document; raises `KeyError` if absent.

* **Return type:**
  [`Document`](_autosummary/vd.base.html.md#vd.base.Document)

#### *async* keys()

Yield document ids.

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### *property* native *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The raw backend handle (escape hatch), or `None`.

#### native_async *: [bool](https://docs.python.org/3/builtins/functions.html#bool)* *= True*

Real non-blocking I/O through the backend’s async SDK.

#### *async* search(query, `*`, limit=10, filter=None, egress=None, \*\*kwargs)

Yield the `limit` documents most similar to `query`.

Same contract as [`vd.AbstractCollection.search()`](_autosummary/vd.html.md#vd.AbstractCollection.search).

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

#### *async* set(key, value)

Insert or replace a document (idempotent upsert).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### supported_filter_operators *: [frozenset](https://docs.python.org/3/builtins/stdtypes.html#frozenset)* *= frozenset({'$and', '$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$not', '$or', '$regex', '$startswith'})*

the full language.
Adapters narrow this; [`search()`](_autosummary/vd.search.html.md#module-vd.search) validates against it.

* **Type:**
  Filter operators this backend can honor. Default

#### *async* upsert(document)

Insert or replace `document`.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* vd.AsyncClient(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

The async sibling of [`Client`](_autosummary/vd.html.md#vd.Client).

Same operations — collection create / fetch / drop / list — exposed as
awaitables and async iterators. Construct via [`vd.connect_async()`](_autosummary/vd.html.md#vd.connect_async).

### *class* vd.AsyncClientWrapper(sync_client)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Adapt a sync [`Client`](_autosummary/vd.html.md#vd.Client) to the [`AsyncClient`](_autosummary/vd.html.md#vd.AsyncClient)
contract by dispatching every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread).

Use [`connect_async()`](_autosummary/vd.html.md#vd.connect_async) rather than instantiating this directly.

* **Parameters:**
  **sync_client** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – A live [`Client`](_autosummary/vd.html.md#vd.Client) (typically obtained from [`vd.connect()`](_autosummary/vd.html.md#vd.connect)).

#### native_async

Always `False` for this wrapper.

* **Type:**
  [*bool*](https://docs.python.org/3/builtins/functions.html#bool)

#### *property* client *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

Pass through to the wrapped client’s `client`.

#### *async* close()

Release backend resources. Calls `close()` on the sync client if present.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection; raise `ValueError` if it exists.

* **Return type:**
  [`AsyncCollection`](_autosummary/vd.base.html.md#vd.base.AsyncCollection)

#### *async* delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`AsyncCollection`](_autosummary/vd.base.html.md#vd.base.AsyncCollection)

#### *async* get_or_create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Return collection `name`, creating it if missing.

* **Return type:**
  [`AsyncCollection`](_autosummary/vd.base.html.md#vd.base.AsyncCollection)

#### *async* list_collections()

Yield collection names.

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### *property* sync *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The underlying sync [`Client`](_autosummary/vd.html.md#vd.Client) — a documented escape hatch.

### *class* vd.AsyncCollection(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

The async sibling of [`Collection`](_autosummary/vd.html.md#vd.Collection).

Same conceptual surface — storage + `search` — but every method is
awaitable and iterators are [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator). The mapping
interface is exposed as explicit `get` / `set` / `delete` / `keys`
/ `count` methods (the stdlib’s `MutableMapping` ABC has no async
counterpart; explicit methods are the Motor / aiopg convention).

Construct via [`vd.connect_async()`](_autosummary/vd.html.md#vd.connect_async); the universal
[`AsyncCollectionWrapper`](_autosummary/vd.html.md#vd.AsyncCollectionWrapper) in [`vd.asynchronous`](_autosummary/vd.asynchronous.html.md#module-vd.asynchronous) adapts every
backend to this protocol by dispatching to the sync API through
[`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread). Backends with native async SDKs override the
wrapper and additionally satisfy [`SupportsNativeAsync`](_autosummary/vd.html.md#vd.SupportsNativeAsync).

### *class* vd.AsyncCollectionWrapper(sync_collection)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Adapt a sync [`Collection`](_autosummary/vd.html.md#vd.Collection) to the [`AsyncCollection`](_autosummary/vd.html.md#vd.AsyncCollection)
contract by dispatching every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread).

Use [`connect_async()`](_autosummary/vd.html.md#vd.connect_async) rather than instantiating this directly — it
will pick this wrapper or a native async adapter as appropriate.

* **Parameters:**
  **::** (*sync_collection*) – A live [`Collection`](_autosummary/vd.html.md#vd.Collection) (typically obtained from a
  [`Client`](_autosummary/vd.html.md#vd.Client)).

#### native_async

Always `False` for this wrapper. The wrapper still satisfies
[`SupportsNativeAsync`](_autosummary/vd.html.md#vd.SupportsNativeAsync) structurally (the attribute is
present), but the boolean tells callers that I/O is happening in a
thread pool rather than on the event loop. Prefer a native
implementation for high-concurrency workloads.

* **Type:**
  [*bool*](https://docs.python.org/3/builtins/functions.html#bool)

#### *async* add_documents(documents, `*`, batch_size=100)

Batch upsert — mirrors [`add_documents()`](_autosummary/vd.html.md#vd.AbstractCollection.add_documents).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* count()

Return the number of documents.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### *async* delete(key)

Delete a document; raises `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* get(key)

Fetch one document; raises `KeyError` if absent.

* **Return type:**
  [`Document`](_autosummary/vd.base.html.md#vd.base.Document)

#### *async* keys()

Yield document ids.

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### *property* native *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

Pass through to the wrapped collection’s `native`.

#### native_async *: [bool](https://docs.python.org/3/builtins/functions.html#bool)* *= False*

This wrapper offloads to a thread pool; it doesn’t do non-blocking I/O.

#### *async* search(query, `*`, limit=10, filter=None, egress=None, \*\*kwargs)

Yield the `limit` documents most similar to `query`.

The underlying search runs once on a worker thread; results stream
from memory. (Most backends’ sync `search` already returns a list
or a fully-realized iterator under the hood.)

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

#### *async* set(key, value)

Insert or replace a document (idempotent upsert).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* sync *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The underlying sync [`Collection`](_autosummary/vd.html.md#vd.Collection) — a documented escape hatch.

#### *async* upsert(document)

Insert or replace `document`.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* vd.BM25Index(collection, \*, filter=None, tokenize=<function \_tokenize>, k1=1.5, b=0.75, engine='python')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A reusable Okapi BM25 index over a vd collection’s stored `text`.

Builds the **query-independent** term statistics — postings lists
(`term -> [(doc, tf)]`), document lengths, and the mean length — once
in `__init__()`, then answers many queries against them via
[`search()`](_autosummary/vd.search.html.md#module-vd.search). This is the build-once / query-many companion to
[`bm25_lexical_search()`](_autosummary/vd.html.md#vd.bm25_lexical_search) (which builds a throwaway index for a single
query): for batch evaluation or any repeated querying of the same
collection it turns an O(N · Q) workload (re-tokenizing every document on
every query) into O(N + scoring · Q).

Construction is **O(N)** in the collection size; each [`search()`](_autosummary/vd.search.html.md#module-vd.search) is
O(matching documents). Fine for prototypes and collections up to ~100k
documents; for larger workloads switch to a backend with a native text
index (weaviate, elasticsearch, redis, lancedb, …).

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Any vd Collection (or mapping-like `id -> obj` exposing `.text` and
    `.metadata`). Documents whose `text` is empty contribute zero score
    and are dropped at build time.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Canonical `vd` metadata filter, applied **once** at build time (via
    [`vd.filters.matches_filter()`](_autosummary/vd.filters.html.md#vd.filters.matches_filter)) so the index covers only the
    matching documents and its statistics reflect that subset.
  * **tokenize** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Tokenizer (default: lowercased `\w+` tokens). Pass a custom one for
    stemming, CJK, etc.
  * **k1** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – The Okapi hyperparameters [`search()`](_autosummary/vd.search.html.md#module-vd.search) uses when it is given none.
  * **b** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – The Okapi hyperparameters [`search()`](_autosummary/vd.search.html.md#module-vd.search) uses when it is given none.
  * **engine** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – `"python"` (default): the pure-Python postings index, no dependency,
    `k1`/`b` free at query time. `"bm25s"`: the scores are computed
    once at build time by [bm25s](https://github.com/xhluca/bm25s) (MIT;
    `pip install vd[bm25s]`), which answers a query with common words
    tens to hundreds of times faster past ~10k documents. Same scores (to
    float32 rounding) and the same ranking, up to the order of scores that
    are equal to that rounding. Other `k1`/`b` at query time cost one
    more build each. See `BM25_ENGINES`.

### Examples

```pycon
>>> import vd
>>> c = vd.connect('memory').create_collection('t', dimension=2)
>>> c['a'] = vd.Document(id='a', text='the quick brown fox', vector=[1.0, 0.0])
>>> c['b'] = vd.Document(id='b', text='lazy dog sleeps', vector=[0.0, 1.0])
>>> index = vd.BM25Index(c)
>>> index.search('quick fox', limit=1)[0]['id']
'a'
```

#### search(query_text, `*`, limit=10, k1=None, b=None)

Okapi BM25 scores for `query_text` over the indexed documents.

Returns result dicts in the same shape as [`Collection.search()`](_autosummary/vd.html.md#vd.Collection.search) —
`{"id", "text", "score", "metadata"}` — sorted by descending score,
ties in document order. `k1` / `b` are the standard Okapi
hyperparameters, defaulting to the index’s; every engine accepts other
values per query (the `"bm25s"` engine builds one more index for each
new pair, so its fast path is the build-time pair).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### *exception* vd.BackendNotInstalledError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError), [`ImportError`](https://docs.python.org/3/builtins/exceptions.html#ImportError)

Raised when a known backend’s Python package is not installed.

Distinct from an *unknown* backend name (a plain `ValueError`): the
backend exists in `vd`’s provider registry, but its client library is
missing. The message carries the `pip install` command to fix it.

### *class* vd.Client(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A live connection to one backend: `Mapping[str, Collection]`.

Collections are created explicitly (so create-time parameters such as
`dimension` and `metric` can be supplied) and fetched either by
[`get_collection()`](_autosummary/vd.html.md#vd.Client.get_collection) or by mapping access `client[name]`.

#### create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection; raise `ValueError` if it exists.

* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### list_collections()

Iterate collection names.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### *class* vd.Collection(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A collection of documents: `MutableMapping[str, Document]` + `search`.

The mapping half is storage; [`search()`](_autosummary/vd.search.html.md#module-vd.search) is the single retrieval
extension. This minimal surface is everything `vd`’s tooling depends on.
Batch insertion is an *optional* capability — see [`SupportsBatch`](_autosummary/vd.html.md#vd.SupportsBatch).

#### search(query, `*`, limit=10, filter=None, egress=None, \*\*kwargs)

Return the `limit` documents most similar to `query`.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### *class* vd.Document(id, text='', vector=None, metadata=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The unit stored in a [`Collection`](_autosummary/vd.html.md#vd.Collection).

* **Parameters:**
  * **id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Unique identifier; the key under which the document lives in a
    collection.
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text content. May be empty for vector-first use cases where no
    text is associated with a vector.
  * **vector** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – The embedding. If `None` when written, the collection embeds
    `text` with its client’s `embedder` — or raises
    [`EmbeddingRequiredError`](_autosummary/vd.html.md#vd.EmbeddingRequiredError) if none is configured.
  * **metadata** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Arbitrary metadata, used for filtering and carried through search
    results.

### Examples

```pycon
>>> doc = Document(id="doc1", text="Hello world")
>>> doc.id, doc.text, doc.metadata
('doc1', 'Hello world', {})
>>> Document(id="v1", vector=[0.1, 0.2]).text
''
```

### *exception* vd.EmbeddingRequiredError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError), [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

Raised when text is given but no embedder is configured.

`vd` operates on vectors. Passing raw text to `collection[key] = text`
or `collection.search(text)` only works when the [`Client`](_autosummary/vd.html.md#vd.Client) was
created with an `embedder`. Otherwise, pass a [`Document`](_autosummary/vd.html.md#vd.Document) with a
`vector` (or a pre-computed query vector) directly.

### *exception* vd.StaticIndexError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError)

Raised on a write to a static (immutable) index.

Some backends — notably a plain FAISS flat index — build an index that
cannot accept incremental `__setitem__` / `__delitem__` after creation.
Such collections set `AbstractCollection.supports_incremental_writes`
to `False` and raise this on write. Callers branch on that flag *before*
triggering the error, and use the adapter’s documented `rebuild()` path.

### *class* vd.SupportsBatch(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A collection that supports efficient batch insertion.

`add_documents` and `upsert` are *not* part of the minimal
[`Collection`](_autosummary/vd.html.md#vd.Collection) contract. Every adapter built on
[`AbstractCollection`](_autosummary/vd.html.md#vd.AbstractCollection) happens to provide them, but generic code
should still feature-discover:

```default
if isinstance(collection, SupportsBatch):
    collection.add_documents(many_docs, batch_size=256)
```

### *class* vd.SupportsHybrid(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A collection that supports native hybrid (dense + lexical) search.

Hybrid search has no syntactic convergence across vector databases, so it
is an opt-in capability, never baseline. Prefer the top-level
[`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search) — it dispatches to this protocol when the
collection implements it and falls back to a pure-Python BM25 + RRF
fusion otherwise. Feature-discover directly only when you specifically
need to refuse the fallback path:

```default
if isinstance(collection, SupportsHybrid):
    hits = collection.hybrid_search("query text", limit=20)
```

The portable contract is **Reciprocal Rank Fusion** (every native backend
supports it). Weighted-blend (`alpha`) and other backend-specific
fusion variants are accepted via `**kwargs` and documented per adapter
— they are not portable across backends.

* **Parameters:**
  * **query** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *or* [*list*](https://docs.python.org/3/builtins/stdtypes.html#list) *[*[*float*](https://docs.python.org/3/builtins/functions.html#float) *]*) – Query text (embedded via the collection’s embedder if configured)
    or a pre-computed query vector for the dense side.
  * **query_text** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *,* *optional*) – Explicit text for the lexical side. Defaults to `query` when
    `query` is a string. **Required** when `query` is a vector.
  * **limit** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – Number of fused results to return.
  * **filter** ([*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict) *,* *optional*) – Canonical `vd` metadata filter applied to both sub-searches.
  * **k_dense** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – How many results to fetch from each sub-search before fusion.
    Both default to `max(4 * limit, 50)`. Widen for higher recall.
  * **k_lexical** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – How many results to fetch from each sub-search before fusion.
    Both default to `max(4 * limit, 50)`. Widen for higher recall.
  * **rrf_k** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – Reciprocal Rank Fusion constant (typically 60).
  * **egress** (*callable* *,* *optional*) – Transform applied to each fused result before it is yielded.
  * **\*\*kwargs** – Backend-specific knobs (e.g. `alpha=0.7` on weaviate,
    `ranker="weighted"` on milvus). Documented per adapter.

### *class* vd.SupportsNativeAsync(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

Marker protocol set on async clients/collections that use a backend’s
native async SDK rather than the universal [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread)
wrapper.

Why care: in high-concurrency event-loop apps (FastAPI, Starlette, etc.),
a `to_thread`-wrapped backend still blocks a worker thread per request.
For real non-blocking I/O, prefer collections that satisfy this protocol.
The wrapper sets this attribute to `False`; native adapters set it to
`True`. `isinstance(c, SupportsNativeAsync)` matches both — check
`c.native_async` for the boolean.

### *class* vd.TimeIndexedCollection(collection, \*, ts_field='ts', ts_parser=<function to_datetime>, epoch_field=None)

Bases: [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

Time-indexed wrapper over any vd `Collection`.

Maintains a sorted `(ts_epoch, id)` index alongside the underlying
collection. Each stored document MUST carry a timestamp in its metadata
under `ts_field` (default `"ts"`). The stored value is normalized to
an ISO-8601 string in UTC, and stored as a number too, under
`epoch_field`: that is what [`search_window()`](_autosummary/vd.html.md#vd.TimeIndexedCollection.search_window) filters on.

* **Parameters:**
  * **collection** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)) – Any vd Collection (MutableMapping + `search`).
  * **ts_field** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Metadata key holding the timestamp.
  * **ts_parser** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)]) – Optional custom parser `Any -> datetime`. Defaults to
    [`to_datetime()`](_autosummary/vd.html.md#vd.to_datetime). A naive datetime counts as UTC.
  * **epoch_field** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Metadata key for the time as a number (seconds since 1970). Defaults to
    `"<ts_field>_epoch"`. The wrapper owns it: it overwrites what is there.

### Notes

The index is rebuilt on construction from whatever the underlying
collection already contains (so the wrapper is safe to re-wrap a persisted
collection across process restarts).

After a change made directly in the underlying collection, call [`reindex()`](_autosummary/vd.html.md#vd.TimeIndexedCollection.reindex).
Until then [`query_window()`](_autosummary/vd.html.md#vd.TimeIndexedCollection.query_window) does not see it, and [`search_window()`](_autosummary/vd.html.md#vd.TimeIndexedCollection.search_window) can miss
it on a database that compares numbers only.

Documents stored without `epoch_field` (by an earlier version, or directly) are
found too, but while there are any, [`search_window()`](_autosummary/vd.html.md#vd.TimeIndexedCollection.search_window) filters the results itself.
`reindex(write=True)` adds the number to them.

#### *property* base *: [MutableMapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)*

The wrapped underlying collection.

#### query_window(start=None, end=None, `*`, filt=None)

Yield documents with `start <= ts < end`, in chronological order.

`start` / `end` may be `None` for half-open infinity. `filt` is
an optional MongoDB-style predicate applied to document metadata,
evaluated client-side (so it works on any backend).

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`Document`](_autosummary/vd.base.html.md#vd.base.Document)]

#### reindex(`*`, write=False)

Force-rebuild the in-memory time index from the underlying collection.

With `write=True`, also store the time as a number in the documents that lack
it (each is written again, with the vector it has; nothing else changes).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### search_window(query, `*`, start=None, end=None, limit=10, filt=None, \*\*kwargs)

Semantic search restricted to a time window.

The database filters on `epoch_field`, when every document has it, and on the
ISO text too where it can compare text, for a document that was changed directly
in it. Otherwise the window is applied to the results, reading on until `limit`
are found: as exact, but slower.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

#### time_range()

Return `(min_ts, max_ts)` as aware datetimes, or None if empty.

```pycon
>>> from vd import connect, Document
>>> import hashlib
>>> emb = lambda t: [b/128.0-1.0 for b in hashlib.md5(t.encode()).digest()[:4]]
>>> col = connect('memory', embedder=emb).create_collection('t')
>>> t = TimeIndexedCollection(col)
>>> t['a'] = Document(id='a', text='x', metadata={'ts': '2025-01-01'})
>>> t['b'] = Document(id='b', text='y', metadata={'ts': '2025-03-01'})
>>> [d.isoformat() for d in t.time_range()]
['2025-01-01T00:00:00+00:00', '2025-03-01T00:00:00+00:00']
```

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)]]

#### window_iter(window='1d', \*, start=None, end=None, reducer=<function count_docs>, skip_empty=False, align=True)

Yield `(window_start, window_end, reducer_value)` over fixed windows.

* **Parameters:**
  * **window** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`timedelta`](https://docs.python.org/3/library/datetime.html#datetime.timedelta), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float)]) – Window size. See [`parse_window()`](_autosummary/vd.html.md#vd.parse_window) for accepted forms.
  * **start** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Override the data range. Default: actual min/max ts in the index.
  * **end** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Override the data range. Default: actual min/max ts in the index.
  * **reducer** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Document`](_autosummary/vd.base.html.md#vd.base.Document)]], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Callable taking the iterable of in-window `Document` objects. Default
    is [`count_docs()`](_autosummary/vd.html.md#vd.count_docs). See also [`mean_vector()`](_autosummary/vd.html.md#vd.mean_vector).
  * **skip_empty** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, omit windows that contained zero documents.
  * **align** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True (default), align `start` to the previous midnight (for
    daily windows) or to `window`-rounded boundary so downstream
    joins are clean. If False, use the literal `start`.
* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### *exception* vd.UnsupportedCapabilityError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError), [`NotImplementedError`](https://docs.python.org/3/builtins/exceptions.html#NotImplementedError)

Raised when an operation needs a capability the backend lacks.

Prefer feature-discovery — `isinstance(collection, SupportsHybrid)` — over
catching this, but it is the clear, typed fallback when an optional
operation is called on a backend that does not implement it.

### *exception* vd.UnsupportedFilterError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError), [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError)

Raised when a metadata filter uses an operator a backend cannot honor.

The canonical, backend-agnostic filter language lives in [`vd.filters`](_autosummary/vd.filters.html.md#module-vd.filters)
(a MongoDB-style JSON dialect). When a filter uses an operator outside a
backend’s documented subset — or one that does not exist at all — this is
raised, so the caller can simplify the filter or drop to the backend’s
native filter via the escape hatch (`collection.native`).

### *exception* vd.VdError

Bases: [`Exception`](https://docs.python.org/3/builtins/exceptions.html#Exception)

Base class for every error `vd` raises on its own behalf.

### *class* vd.WindowSlice(start, end)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A time window: `[start, end)`.

### vd.benchmark_insert(collection, n_documents=100, `*`, text_length=100, batch_size=10)

Benchmark document insertion performance.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to benchmark
  * **n_documents** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of documents to insert
  * **text_length** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Length of test documents
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for insertion
* **Returns:**
  Benchmark results
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> results = vd.benchmark_insert(docs, n_documents=50)
```

### vd.benchmark_search(collection, query, `*`, n_queries=100, limit=10)

Benchmark search performance on a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to benchmark
  * **query** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Query text to use
  * **n_queries** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of queries to run
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of results per query
* **Returns:**
  Benchmark results with:
  - total_time: Total time for all queries
  - avg_latency: Average query latency
  - min_latency: Minimum latency
  - max_latency: Maximum latency
  - p50, p95, p99: Latency percentiles
  - queries_per_second: Throughput
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> # Add some documents...
>>> results = vd.benchmark_search(docs, "test query", n_queries=50)
```

### vd.bm25_lexical_search(collection, query_text, `*`, limit=10, filter=None, k1=1.5, b=0.75)

Brute-force BM25 lexical search over a vd collection’s stored `text`.

Builds a throwaway [`BM25Index`](_autosummary/vd.html.md#vd.BM25Index) over `collection` and runs a single
query against it. Used as the default lexical side of [`hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search)
when a collection does not implement [`SupportsHybrid`](_autosummary/vd.html.md#vd.SupportsHybrid).

Cost is **O(N)** in the collection size — fine for prototypes and
collections up to ~100k documents. **For repeated queries over the same
collection, build a** [`BM25Index`](_autosummary/vd.html.md#vd.BM25Index) **once and call**
[`BM25Index.search()`](_autosummary/vd.html.md#vd.BM25Index.search) **per query** instead of calling this function in a
loop — the term statistics are then computed once rather than on every call.
For larger workloads, switch to a backend with native hybrid search
(weaviate, elasticsearch, redis, lancedb, …) or pass a custom `lexical_search`
callable to [`hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search) that consults a real text index.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Any vd Collection. Documents whose `text` is empty contribute zero
    score and are filtered out of the result.
  * **query_text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The lexical query.
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Maximum number of results.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Canonical `vd` metadata filter. Applied client-side via
    [`vd.filters.matches_filter()`](_autosummary/vd.filters.html.md#vd.filters.matches_filter).
  * **k1** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – BM25 hyperparameters. Defaults match the standard Okapi BM25.
  * **b** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – BM25 hyperparameters. Defaults match the standard Okapi BM25.
* **Returns:**
  Result dicts in the same shape as [`Collection.search()`](_autosummary/vd.html.md#vd.Collection.search) —
  `{"id", "text", "score", "metadata"}` — sorted by descending score.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> c = vd.connect('memory').create_collection('t', dimension=2)
>>> c['a'] = vd.Document(id='a', text='the quick brown fox', vector=[1.0, 0.0])
>>> c['b'] = vd.Document(id='b', text='lazy dog sleeps', vector=[0.0, 1.0])
>>> hits = bm25_lexical_search(c, 'quick fox', limit=1)
>>> hits[0]['id']
'a'
```

### vd.check_requirements(backend, `*`, verbose=True)

Diagnose whether `backend` is ready to use, and say what to do if not.

Runs an installed-check plus archetype-specific checks (embedded / server /
managed), then computes the single most useful *next step*.

* **Parameters:**
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – A provider name (see [`vd.list_all_backends()`](_autosummary/vd.html.md#vd.list_all_backends)).
  * **verbose** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Print a human-readable report (in addition to returning the dict).
* **Returns:**
  `{"backend", "archetype", "ok", "checks", "next_step"}` where
  `checks` is a list of `{"name", "ok", "detail"}` records.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> report = check_requirements('memory', verbose=False)
>>> report['ok']
True
```

### vd.chunk_documents(documents, chunk_size=500, `*`, overlap=50, strategy='chars', id_template='{doc_id}_chunk_{chunk_num}', preserve_metadata=True)

Chunk multiple documents while preserving metadata.

* **Parameters:**
  * **documents** ([`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]) – Iterator of (doc_id, text) or (doc_id, text, metadata) tuples
  * **chunk_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Size of each chunk
  * **overlap** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Overlap between chunks
  * **strategy** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Chunking strategy (see chunk_text)
  * **id_template** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Template for chunk IDs. Can use {doc_id} and {chunk_num}
  * **preserve_metadata** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to copy metadata to all chunks
* **Yields:**
  *tuple* – (chunk_id, chunk_text, metadata) tuples
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*tuple*](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)]]

### Examples

```pycon
>>> docs = [('doc1', 'Long text...', {'author': 'Alice'})]
>>> chunks = list(chunk_documents(docs, chunk_size=20))
>>> len(chunks) >= 1
True
```

### vd.chunk_text(text, chunk_size=500, `*`, overlap=50, strategy='chars', preserve_sentences=True)

Chunk text into smaller pieces.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to chunk
  * **chunk_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Target size of each chunk (in characters or tokens depending on strategy)
  * **overlap** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of characters/tokens to overlap between chunks. Must be smaller than
    `chunk_size` where chunks are cut by size (words, or chars without
    `preserve_sentences`)
  * **strategy** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – 

    Chunking strategy:
    - ’chars’: Character-based chunking
    - ’words’: Word-based chunking
    - ’sentences’: Sentence-based chunking
    - ’paragraphs’: Paragraph-based chunking
  * **preserve_sentences** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Try to avoid breaking sentences when using chars/words strategy
* **Returns:**
  List of text chunks
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### Examples

```pycon
>>> text = "This is sentence one. This is sentence two. This is sentence three."
>>> chunks = chunk_text(text, chunk_size=30, strategy='chars')
>>> len(chunks) >= 2
True
```

```pycon
>>> chunks = chunk_text(text, strategy='sentences')
>>> len(chunks)
3
```

### vd.clean_text(text, `*`, lowercase=False, remove_extra_whitespace=True, remove_urls=False, remove_emails=False, remove_numbers=False, remove_punctuation=False)

Clean and normalize text.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to clean
  * **lowercase** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Convert to lowercase
  * **remove_extra_whitespace** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Collapse multiple spaces/newlines
  * **remove_urls** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Remove URLs
  * **remove_emails** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Remove email addresses
  * **remove_numbers** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Remove numbers
  * **remove_punctuation** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Remove punctuation
* **Returns:**
  Cleaned text
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> text = "Hello   World!  Visit https://example.com"
>>> clean_text(text, remove_urls=True)
'Hello World! Visit'
>>> clean_text(text, lowercase=True, remove_punctuation=True)
'hello world visit httpsexamplecom'
```

### vd.collection_stats(collection)

Compute comprehensive statistics for a collection.

* **Parameters:**
  **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to analyze
* **Returns:**
  Statistics including:
  - total_documents: Number of documents
  - avg_text_length: Average text length in characters
  - min_text_length: Minimum text length
  - max_text_length: Maximum text length
  - total_chars: Total characters across all documents
  - metadata_fields: Set of all metadata fields used
  - metadata_field_counts: Count of documents with each metadata field
  - embedding_dimension: Dimension of embeddings (if available)
  - has_vectors: Number of documents with vectors
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> docs['doc1'] = ("Hello", {'category': 'greeting'})
>>> stats = vd.collection_stats(docs)
>>> print(stats['total_documents'])
1
```

### vd.compare_backends(names, `*`, characteristics=None)

Return a `{name: {characteristic: value}}` table for the given providers.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### vd.connect(backend, `*`, embedder=None, \*\*backend_kwargs)

Connect to a vector database backend and return its [`Client`](_autosummary/vd.base.html.md#vd.base.Client).

This is the single entry point of `vd`. Switching vector databases is a
one-argument change here.

* **Parameters:**
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Backend name: `"memory"`, `"chroma"`, `"qdrant"`, `"faiss"`,
    `"lancedb"`, `"sqlite_vec"`, `"duckdb"`, `"pgvector"`,
    `"pinecone"`, … Run [`vd.list_backends()`](_autosummary/vd.html.md#vd.list_backends) for what is installed.
  * **embedder** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – A `text -> vector` function. Supply it only if you want the
    *convenience* of passing raw text to `collection[key] = "text"` and
    `collection.search("query text")`. `vd` never embeds on its own —
    with no embedder, pass [`Document`](_autosummary/vd.base.html.md#vd.base.Document) objects with vectors
    and pre-computed query vectors.
  * **\*\*backend_kwargs** – Backend-specific connection options (`persist_directory`, `url`,
    `api_key`, `path`, …). See each adapter’s docstring.
* **Returns:**
  A connected client — a `Mapping` of collection name to collection.
* **Return type:**
  [`Client`](_autosummary/vd.base.html.md#vd.base.Client)

### Examples

```pycon
>>> client = connect('memory')
>>> client = connect('chroma', persist_directory='./db')
>>> client = connect('qdrant', url='http://localhost:6333')
```

### *async* vd.connect_async(backend, `*`, native=True, \*\*kwargs)

Async sibling of [`vd.connect()`](_autosummary/vd.html.md#vd.connect).

Returns an [`AsyncClient`](_autosummary/vd.html.md#vd.AsyncClient). When the backend has a native async
client (see [`list_async_backends()`](_autosummary/vd.html.md#vd.list_async_backends); today `qdrant`), its registered
factory decides: it may return a native client doing real non-blocking
I/O (qdrant with `url=`) or the wrapper (embedded qdrant, whose async
client would block the loop). Every other backend goes
through the universal [`AsyncClientWrapper`](_autosummary/vd.html.md#vd.AsyncClientWrapper), built on
[`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread). Check `client.native_async` to tell them
apart.

* **Parameters:**
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Backend name — same vocabulary as [`vd.connect()`](_autosummary/vd.html.md#vd.connect).
  * **native** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use the backend’s native async client when one is registered
    (default). `False` forces the `to_thread` wrapper around the
    sync adapter.
  * **\*\*kwargs** – Forwarded to the native client’s constructor, or to
    [`vd.connect()`](_autosummary/vd.html.md#vd.connect) for the wrapper. Both take the same arguments
    (`embedder`, `url`, `path`, …).
* **Returns:**
  A live async client. `await` once at session start:
  ```default
  client = await vd.connect_async("memory")
  ```
* **Return type:**
  [`AsyncClient`](_autosummary/vd.base.html.md#vd.base.AsyncClient)

### Examples

```pycon
>>> import asyncio, vd
>>> async def go():
...     client = await vd.connect_async("memory")
...     col = await client.create_collection("docs", dimension=2)
...     await col.set("a", vd.Document(id="a", text="x", vector=[1.0, 0.0]))
...     return await col.count()
>>> asyncio.run(go())
1
```

### vd.connect_from_config(path=None, `*`, profile=None, apply_env=True, embedder=None, \*\*overrides)

Connect to a backend using configuration from a file.

* **Parameters:**
  * **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Path to configuration file. If not provided, searches for default
    config files.
  * **profile** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Profile name to use from configuration. Defaults to ‘default’ or
    the VD_PROFILE environment variable.
  * **apply_env** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to apply environment variable overrides
  * **embedder** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – Optional `text -> vector` convenience embedder, passed to
    [`vd.connect()`](_autosummary/vd.html.md#vd.connect). A vd config file describes the *backend
    connection*, not embedding — embedding stays the caller’s concern.
  * **\*\*overrides** – Additional keyword arguments to override configuration values
* **Returns:**
  Connected client instance
* **Return type:**
  [`Client`](_autosummary/vd.base.html.md#vd.base.Client)

### Examples

```pycon
>>> # With a config file
>>> client = connect_from_config('vd.yaml')
```

```pycon
>>> # With a specific profile
>>> client = connect_from_config('vd.yaml', profile='production')
```

```pycon
>>> # With environment variable VD_PROFILE=dev
>>> client = connect_from_config()
```

```pycon
>>> # With overrides
>>> client = connect_from_config('vd.yaml', persist_directory='./data')
```

### vd.copy_collection(source, target, `*`, batch_size=100, preserve_vectors=True)

Copy a collection with flexible source/target specification.

* **Parameters:**
  * **source** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Either a Collection object or (backend_name, collection_name) tuple
  * **target** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)] | [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Either a Collection object or (backend_name, collection_name, config) tuple
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for copying
  * **preserve_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to preserve vectors
* **Returns:**
  Migration statistics
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> # Copy between backends
>>> stats = vd.copy_collection(
...     source=('memory', 'docs'),
...     target=('chroma', 'docs', {'persist_directory': './data'}),
... )
```

### vd.cosine_similarity(vec1, vec2)

Cosine similarity of two vectors (1.0 identical, 0.0 orthogonal).

### Examples

```pycon
>>> cosine_similarity([1.0, 0.0], [1.0, 0.0])
1.0
>>> cosine_similarity([1.0, 0.0], [0.0, 1.0])
0.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### vd.count_docs(docs)

`len` reducer that also handles generator inputs.

```pycon
>>> count_docs(iter([1, 2, 3]))
3
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.create_example_config(format='yaml')

Generate an example configuration file content.

* **Parameters:**
  **format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Format of configuration: ‘yaml’ or ‘toml’
* **Returns:**
  Example configuration as a string
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> yaml_config = create_example_config('yaml')
>>> print(yaml_config)
>>> toml_config = create_example_config('toml')
```

### vd.deduplicate_results(results, `*`, key='id', keep='first')

Remove duplicate results.

* **Parameters:**
  * **results** ([`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Search results
  * **key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Field to check for duplicates
  * **keep** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Which duplicate to keep: ‘first’ or ‘highest_score’
* **Yields:**
  *dict* – Deduplicated results
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> results = [
...     {'id': 'doc1', 'score': 0.9},
...     {'id': 'doc1', 'score': 0.8},
...     {'id': 'doc2', 'score': 0.7}
... ]
>>> unique = list(deduplicate_results(iter(results)))
>>> len(unique)
2
```

### vd.euclidean_distance(vec1, vec2)

Euclidean (L2) distance between two vectors.

### Examples

```pycon
>>> euclidean_distance([1.0, 0.0], [1.0, 0.0])
0.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### vd.export_collection(collection, output_path, `*`, format='jsonl', \*\*kwargs)

Export a collection to a file in the specified format.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to export
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output file/directory path
  * **format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Export format: ‘jsonl’, ‘json’, ‘directory’
  * **\*\*kwargs** – Additional format-specific options
* **Returns:**
  Number of documents exported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> vd.export_collection(docs, 'backup.jsonl')
```

### vd.export_to_directory(collection, output_dir, `*`, include_vectors=True)

Export collection as a directory with one JSON file per document.

Useful for version control and easy browsing.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to export
  * **output_dir** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output directory path
  * **include_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to include vectors
* **Returns:**
  Number of documents exported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.export_to_json(collection, output_path, `*`, include_vectors=True, indent=2)

Export a collection to JSON format.

Creates a JSON array of all documents.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to export
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output file path
  * **include_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to include embedding vectors
  * **indent** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – JSON indentation (None for compact)
* **Returns:**
  Number of documents exported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.export_to_jsonl(collection, output_path, `*`, include_vectors=True)

Export a collection to JSONL (JSON Lines) format.

Each line is a JSON object representing a document.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to export
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output file path
  * **include_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to include embedding vectors in the export
* **Returns:**
  Number of documents exported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> docs['doc1'] = "Hello"
>>> vd.export_to_jsonl(docs, 'backup.jsonl')
1
```

### vd.extract_metadata(text, `*`, extract_title=True, extract_length=True, extract_word_count=True, extract_language=False)

Extract metadata from text.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to analyze
  * **extract_title** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Extract first line as title
  * **extract_length** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Add text length
  * **extract_word_count** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Add word count
  * **extract_language** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Detect language (requires langdetect)
* **Returns:**
  Extracted metadata
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> text = "My Title\n\nThis is the content."
>>> meta = extract_metadata(text)
>>> meta['title']
'My Title'
>>> meta['char_count']
30
```

### vd.find_duplicates(collection, `*`, threshold=0.95, method='cosine')

Find near-duplicate documents in a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to analyze
  * **threshold** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Similarity threshold above which documents are considered duplicates
  * **method** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Similarity method: ‘cosine’ or ‘exact’
* **Returns:**
  List of (doc_id1, doc_id2, similarity) tuples for duplicates
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> docs['doc1'] = "Hello world"
>>> docs['doc2'] = "Hello world"
>>> duplicates = vd.find_duplicates(docs)
>>> len(duplicates) > 0
True
```

### vd.find_outliers(collection, `*`, n_neighbors=5, threshold=0.3)

Find outlier documents (those dissimilar to their neighbors).

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to analyze
  * **n_neighbors** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of neighbors to consider
  * **threshold** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Average similarity threshold below which a document is an outlier
* **Returns:**
  List of (doc_id, avg_similarity) for outliers
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> # Add some documents...
>>> outliers = vd.find_outliers(docs)
```

### vd.get_backend_characteristics()

Return a compact `{name: characteristics}` map for comparison tooling.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### vd.get_backend_info(name)

Return one provider’s metadata with `installed`/`has_adapter` flags.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### vd.get_install_instructions(name)

Return a human-readable setup blurb for one provider.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.health_check_backend(backend_name, \*\*config)

Check if a backend is healthy and accessible.

* **Parameters:**
  * **backend_name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Backend name to check
  * **\*\*config** – Backend-specific configuration
* **Returns:**
  Health report with keys:
  - status: ‘healthy’, ‘unhealthy’, or ‘unavailable’
  - available: Whether backend is installed
  - registered: Whether backend is registered
  - message: Status message
  - details: Additional details (if connected successfully)
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> status = vd.health_check_backend('memory')
>>> print(status['status'])
'healthy'
```

### vd.health_check_collection(collection)

Check collection health and compute basic stats.

* **Parameters:**
  **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to check
* **Returns:**
  Health report
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> status = vd.health_check_collection(docs)
```

### vd.hybrid_search(collection, query, `*`, query_text=None, limit=10, filter=None, k_dense=None, k_lexical=None, rrf_k=60, lexical_search=None, egress=None, \*\*kwargs)

Hybrid (dense + lexical) search that works on any vd Collection.

Dispatches to the collection’s native `hybrid_search` when it implements
[`SupportsHybrid`](_autosummary/vd.html.md#vd.SupportsHybrid) (efficient, server-side). Otherwise fuses the
collection’s own dense [`search()`](_autosummary/vd.html.md#vd.Collection.search) with a client-side
lexical scan (default: [`bm25_lexical_search()`](_autosummary/vd.html.md#vd.bm25_lexical_search)) via **Reciprocal Rank
Fusion**.

The portable contract is RRF. Backend-specific knobs (weighted blend
`alpha`, fusion-type variants, native ranker choices) are accepted via
`**kwargs` and forwarded to the adapter when it has a native
implementation; they are ignored by the client-side fallback.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Any vd Collection — native-hybrid or not.
  * **query** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – Query text (embedded by the collection if it has an embedder) or a
    pre-computed query vector. When `query` is a vector, `query_text`
    is **required**.
  * **query_text** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Explicit text for the lexical side. Defaults to `query` when
    `query` is a string.
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of fused results to return.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Canonical `vd` metadata filter, applied to both sub-searches.
  * **k_dense** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – How many results to fetch from each sub-search before fusion. Default
    is `max(4 * limit, 50)` for each side. Widen for higher recall.
  * **k_lexical** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – How many results to fetch from each sub-search before fusion. Default
    is `max(4 * limit, 50)` for each side. Widen for higher recall.
  * **rrf_k** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Reciprocal Rank Fusion constant (typically 60).
  * **lexical_search** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]]]) – Custom `lexical_search(collection, query_text, *, limit, filter,
    \*\*kwargs) -> list[SearchResult]`. Defaults to
    [`bm25_lexical_search()`](_autosummary/vd.html.md#vd.bm25_lexical_search). Used only on the fallback path; on the
    native path it is ignored with a `UserWarning`.
  * **egress** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Per-result transform applied before yielding.
  * **\*\*kwargs** – Extra options. On the native path they are forwarded to the adapter
    (e.g. `alpha=0.7` on weaviate). On the fallback path they are
    ignored.
* **Yields:**
  *dict* – Fused result dicts. `score` is the RRF score on the fallback path,
  or the adapter’s fused score on the native path.
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> col = client.create_collection('docs', dimension=2)
>>> col['a'] = vd.Document(id='a', text='cats purr',
...                        vector=[1.0, 0.0])
>>> col['b'] = vd.Document(id='b', text='dogs bark',
...                        vector=[0.0, 1.0])
>>> hits = list(vd.hybrid_search(col, [0.9, 0.1], query_text='cats',
...                              limit=1))
>>> hits[0]['id']
'a'
```

### *async* vd.hybrid_search_async(collection, query, `*`, query_text=None, limit=10, filter=None, k_dense=None, k_lexical=None, rrf_k=60, lexical_search=None, egress=None, \*\*kwargs)

Async sibling of [`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search).

For a wrapped sync collection, runs [`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search) (native
hybrid if the backend has it, else the client-side BM25 + RRF fallback)
on a worker thread. For a native async collection it awaits the
collection’s own `hybrid_search` if it has one, and otherwise fuses the
collection’s async dense search with a client-side BM25 scan (O(N): it
reads every document) via RRF. On a native collection, an `async def`
`lexical_search` receives the async collection; a sync one receives a
materialized `{id: Document}` dict (every document is read per call)
and runs on a worker thread. Either way the awaitable + async iterator
interface stays uniform.

Parameters mirror [`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search) exactly; see that function for
the full docs.

* **Yields:**
  *dict* – Fused result dicts.
* **Return type:**
  [*AsyncIterator*](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import asyncio, vd
>>> async def go():
...     client = await vd.connect_async("memory")
...     col = await client.create_collection("docs", dimension=2)
...     await col.set("a", vd.Document(id="a", text="cats",
...                                    vector=[1.0, 0.0]))
...     await col.set("b", vd.Document(id="b", text="dogs",
...                                    vector=[0.0, 1.0]))
...     hits = []
...     async for h in vd.hybrid_search_async(col, [0.9, 0.1],
...                                           query_text="cats", limit=1):
...         hits.append(h["id"])
...     return hits
>>> asyncio.run(go())
['a']
```

### vd.id_and_score(result)

Egress: keep `(id, score)`.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### vd.id_only(result)

Egress: keep only the document id.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.id_text_score(result)

Egress: keep `(id, text, score)`.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### vd.import_collection(collection, input_path, `*`, format=None, \*\*kwargs)

Import documents into a collection from a file.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to import into
  * **input_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input file/directory path
  * **format** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Import format: ‘jsonl’, ‘json’, ‘directory’
    If None, inferred from file extension
  * **\*\*kwargs** – Additional format-specific options
* **Returns:**
  Number of documents imported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> vd.import_collection(docs, 'backup.jsonl')
```

### vd.import_from_directory(collection, input_dir, `*`, batch_size=100, skip_existing=False, pattern='\*.json')

Import documents from a directory of JSON files.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to import into
  * **input_dir** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input directory path
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for adding documents
  * **skip_existing** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, skip documents with IDs that already exist
  * **pattern** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – File pattern to match
* **Returns:**
  Number of documents imported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.import_from_json(collection, input_path, `*`, batch_size=100, skip_existing=False)

Import documents from JSON format into a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to import into
  * **input_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input file path
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for adding documents
  * **skip_existing** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, skip documents with IDs that already exist
* **Returns:**
  Number of documents imported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.import_from_jsonl(collection, input_path, `*`, batch_size=100, skip_existing=False)

Import documents from JSONL format into a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to import into
  * **input_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input file path
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for adding documents
  * **skip_existing** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, skip documents with IDs that already exist
* **Returns:**
  Number of documents imported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> vd.import_from_jsonl(docs, 'backup.jsonl')
1
```

### vd.install_backend(backend, `*`, run=False)

Return (and optionally run) the `pip install` command for `backend`.

* **Parameters:**
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Provider name.
  * **run** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If `True`, actually invoke pip in the current interpreter. If
    `False` (the default), only return the command — the caller decides.
* **Returns:**
  The pip command (or a note that nothing is needed).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.install_command(name)

Return the `pip install` command that makes `name` usable.

A backend `vd` has an adapter for installs through `vd`’s own extra
(`vd[<backend>]`), which pins exactly the client libraries that adapter
imports. The extra is double-quoted so the command is safe to paste into
zsh, bash, PowerShell and cmd. Providers without an adapter get their raw
client package(s).

### Examples

```pycon
>>> install_command('qdrant')
'pip install "vd[qdrant]"'
>>> install_command('opensearch')
'pip install opensearch-py'
>>> install_command('memory')
'memory needs no installation (built into vd)'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.list_all_backends()

Return every provider with live `installed` / `has_adapter` flags added.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### vd.list_async_backends()

Return the names of backends with a registered native async client.

Every other backend still works with [`connect_async()`](_autosummary/vd.html.md#vd.connect_async), through the
universal `to_thread` wrapper. Imports every installed adapter first (adapters
register lazily, and a native async client registers with its adapter).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### vd.list_available_backends()

Return providers `vd` can [`connect()`](_autosummary/vd.html.md#vd.connect) *right now*.

A backend is available iff its adapter module imported successfully — which
happens only when its client library is installed. This is exactly the set
of registered backends.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### vd.list_backends()

Return the names of all backends with a registered (importable) adapter.

Imports every installed adapter first (seconds, with several SDKs installed):
adapters are otherwise loaded only when a backend is resolved by name.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### vd.load_config(path=None, `*`, format=None)

Load configuration from a file.

Automatically detects format from file extension if not specified.

* **Parameters:**
  * **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Path to configuration file. If not provided, looks for default
    config files in: ./vd.yaml, ./vd.yml, ./vd.toml, ~/.vd/config.yaml, etc.
  * **format** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Configuration format: ‘yaml’ or ‘toml’. Auto-detected from extension
    if not provided.
* **Returns:**
  Configuration dictionary
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> config = load_config('vd.yaml')
>>> config = load_config('vd.toml')
>>> config = load_config()  # Looks for default config files
```

### vd.matches_filter(metadata, filter)

Return `True` if `metadata` satisfies the MongoDB-style `filter`.

An empty or `None` filter matches everything. Unknown operators raise
[`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError) — they never silently match.

* **Parameters:**
  * **metadata** ([`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – A document’s metadata dict.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – A filter in the canonical `vd` dialect (see the module docstring).
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### Examples

```pycon
>>> matches_filter({'year': 2024}, None)
True
>>> matches_filter({'year': 2024, 'cat': 'tech'},
...                {'year': {'$gte': 2020}, 'cat': 'tech'})
True
>>> matches_filter({'views': 50}, {'views': {'$gte': 10, '$lte': 100}})
True
```

### vd.mean_vector(docs)

Element-wise mean of document embeddings. `None` if empty / no vectors.

```pycon
>>> from vd.base import Document
>>> mean_vector([
...     Document(id='a', text='', vector=[1.0, 2.0]),
...     Document(id='b', text='', vector=[3.0, 4.0]),
... ])
[2.0, 3.0]
>>> mean_vector([]) is None
True
```

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]

### vd.metadata_distribution(collection, field, `*`, top_n=None)

Get the distribution of values for a metadata field.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to analyze
  * **field** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Metadata field name
  * **top_n** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – If specified, return only the top N most common values
* **Returns:**
  Mapping of field values to their counts
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> docs['doc1'] = ("Hello", {'category': 'A'})
>>> docs['doc2'] = ("World", {'category': 'A'})
>>> docs['doc3'] = ("Test", {'category': 'B'})
>>> dist = vd.metadata_distribution(docs, 'category')
>>> print(dist)
{'A': 2, 'B': 1}
```

### vd.migrate_client(source_client, target_client, `*`, collection_names=None, batch_size=100, preserve_vectors=True, progress_callback=None)

Migrate all (or selected) collections from one client to another.

* **Parameters:**
  * **source_client** ([`Client`](_autosummary/vd.base.html.md#vd.base.Client)) – Source database client
  * **target_client** ([`Client`](_autosummary/vd.base.html.md#vd.base.Client)) – Target database client
  * **collection_names** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Specific collections to migrate. If None, migrates all.
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for migration
  * **preserve_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to preserve vectors
  * **progress_callback** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`None`](https://docs.python.org/3/builtins/constants.html#None)]]) – Function called with (collection_name, current, total)
* **Returns:**
  Overall migration statistics
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> source = vd.connect('memory')
>>> target = vd.connect('chroma', persist_directory='./backup')
>>> stats = vd.migrate_client(source, target)
```

### vd.migrate_collection(source_collection, target_collection, `*`, batch_size=100, preserve_vectors=True, progress_callback=None, skip_existing=False)

Migrate a collection from one backend to another.

* **Parameters:**
  * **source_collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Source collection to migrate from
  * **target_collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Target collection to migrate to
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of documents to migrate per batch
  * **preserve_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to preserve pre-computed vectors
  * **progress_callback** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`None`](https://docs.python.org/3/builtins/constants.html#None)]]) – Function called with (current, total) to report progress
  * **skip_existing** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, skip documents that already exist in target
* **Returns:**
  Migration statistics with keys:
  - total: Total documents in source
  - migrated: Number of documents migrated
  - skipped: Number of documents skipped
  - failed: Number of failures
  - errors: List of error messages
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> # Create source and target
>>> source_client = vd.connect('memory')
>>> target_client = vd.connect('chroma', persist_directory='./data')
>>> source = source_client.get_collection('my_docs')
>>> target = target_client.create_collection('my_docs')
>>>
>>> # Migrate
>>> stats = vd.migrate_collection(source, target)
>>> print(f"Migrated {stats['migrated']} documents")
```

### vd.multi_query_search(collection, queries, `*`, limit=10, combine='interleave', filter=None, \*\*kwargs)

Search with multiple queries and combine results.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to search
  * **queries** ([`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Multiple query strings
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Total number of results to return
  * **combine** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – 

    How to combine results:
    - ’interleave’: Interleave results from each query
    - ’concatenate’: Concatenate all results
    - ’union’: Remove duplicates across queries
    - ’best’: Take best results across all queries
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Metadata filter
  * **\*\*kwargs** – Additional search options
* **Yields:**
  *dict* – Search results
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> results = vd.multi_query_search(
...     docs,
...     ["What is AI?", "How does ML work?"],
...     limit=10
... )
```

### vd.normalize_document_input(doc_input, `*`, auto_id=True)

Normalize a flexible document input to a [`Document`](_autosummary/vd.base.html.md#vd.base.Document).

Accepted shapes: a [`Document`](_autosummary/vd.base.html.md#vd.base.Document); a `str` (just text); a
tuple `(text, id)`, `(text, metadata)`, or `(text, id, metadata)`.

* **Parameters:**
  * **doc_input** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple), [`Document`](_autosummary/vd.base.html.md#vd.base.Document)]) – The input to normalize.
  * **auto_id** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When the input carries no id, generate one (vs. leaving it empty).
* **Return type:**
  [`Document`](_autosummary/vd.base.html.md#vd.base.Document)

### Examples

```pycon
>>> normalize_document_input(("Hello", "doc1")).id
'doc1'
>>> normalize_document_input(("Hello", {"k": "v"})).metadata
{'k': 'v'}
>>> normalize_document_input("Hello world").id.startswith('doc_')
True
```

### vd.normalize_whitespace(text)

Normalize whitespace in text.

Replaces tabs, multiple spaces, and multiple newlines with single versions.

* **Parameters:**
  **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to normalize
* **Returns:**
  Normalized text
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> normalize_whitespace("Hello\t\tWorld  \n\n\nTest")
'Hello World \nTest'
```

### vd.parse_window(window)

Parse a window spec into a `timedelta`.

Strings use a trailing unit char: `"1d"`, `"4h"`, `"30m"`, `"15s"`,
`"1w"`. Numbers are treated as seconds. A `timedelta` is returned as-is.

```pycon
>>> parse_window('1d') == timedelta(days=1)
True
>>> parse_window('4h') == timedelta(hours=4)
True
>>> parse_window(3600) == timedelta(hours=1)
True
```

* **Return type:**
  [`timedelta`](https://docs.python.org/3/library/datetime.html#datetime.timedelta)

### vd.print_backends_table()

Print every known vector database, grouped by deployment archetype.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### vd.print_comparison(names)

Print a side-by-side comparison table of the given providers.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### vd.print_recommendation(\*\*kwargs)

Run [`recommend_backend()`](_autosummary/vd.html.md#vd.recommend_backend) and print the recommendation readably.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### vd.provider(name)

Return one provider’s metadata, or `None` if `name` is unknown.

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### vd.providers()

Return the full provider registry as `{name: metadata}`.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### vd.reciprocal_rank_fusion(result_lists, `*`, k=60)

Combine multiple result lists using Reciprocal Rank Fusion.

RRF is a simple yet effective way to combine rankings from multiple sources.

* **Parameters:**
  * **result_lists** ([`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]]) – Multiple lists of search results
  * **k** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Constant for RRF formula (typically 60)
* **Returns:**
  Combined and re-ranked results
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> results1 = [{'id': 'doc1', 'score': 0.9}, {'id': 'doc2', 'score': 0.8}]
>>> results2 = [{'id': 'doc2', 'score': 0.95}, {'id': 'doc3', 'score': 0.7}]
>>> combined = reciprocal_rank_fusion([results1, results2])
```

### vd.recommend_backend(`*`, corpus_size='medium', persistence=True, can_run_docker=True, cloud_ok=True, budget='free', existing_db=None, needs_hybrid=False, air_gapped=False)

Recommend a vector database from a few yes/no facts about the situation.

A direct encoding of the decision framework in the report’s §4. Returns a
primary pick, a runner-up, and the reasoning trail.

* **Parameters:**
  * **corpus_size** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Rough vector count: tiny <100k, small <10M, medium ~10M, large <100M,
    huge >100M.
  * **persistence** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Must data survive a process restart?
  * **can_run_docker** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Can the user run Docker / operate a server process?
  * **cloud_ok** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Is a managed cloud service acceptable (vs. on-prem only)?
  * **budget** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Free-tier-only, or is paid acceptable?
  * **existing_db** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – A database the user already operates — strongly biases the pick.
  * **needs_hybrid** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Need keyword + vector ranking fused in one query?
  * **air_gapped** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Must run with zero network / zero telemetry?
* **Returns:**
  `{"primary", "runner_up", "reasoning", "alternatives"}`.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> rec = recommend_backend(corpus_size='tiny', persistence=False)
>>> rec['primary']
'memory'
>>> rec = recommend_backend(existing_db='postgres')
>>> rec['primary']
'pgvector'
```

### vd.register_async_backend(name, factory=None)

Register a native async client factory for backend `name`.

Use as a class decorator on an [`AsyncAbstractClient`](_autosummary/vd.html.md#vd.AsyncAbstractClient) subclass, or
call it with a `factory` (a class or a function, sync or `async`,
taking the [`connect_async()`](_autosummary/vd.html.md#vd.connect_async) keyword arguments). Once registered,
[`connect_async()`](_autosummary/vd.html.md#vd.connect_async) returns the factory’s client instead of the
`to_thread` wrapper.

### Examples

```pycon
>>> @register_async_backend('example')
... class ExampleAsyncClient(AsyncAbstractClient):
...     ...
```

### vd.register_backend(name)

Class decorator: register an adapter [`Client`](_autosummary/vd.base.html.md#vd.base.Client) under `name`.

### Examples

```pycon
>>> from vd.base import AbstractClient
>>> @register_backend('example')
... class ExampleClient(AbstractClient):
...     ...
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`type`](https://docs.python.org/3/builtins/functions.html#type)], [`type`](https://docs.python.org/3/builtins/functions.html#type)]

### vd.sample_collection(collection, n, `*`, method='random', seed=None)

Sample document IDs from a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to sample from
  * **n** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of documents to sample
  * **method** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Sampling method: ‘random’, ‘first’, ‘diverse’
  * **seed** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Random seed for reproducibility
* **Returns:**
  Sampled document IDs
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> # Add 100 documents...
>>> sample = vd.sample_collection(docs, 10, method='random')
>>> len(sample)
10
```

### vd.save_config(config, path, `*`, format=None)

Save configuration to a file.

* **Parameters:**
  * **config** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Configuration dictionary to save
  * **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to save configuration file
  * **format** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Format to save: ‘yaml’ or ‘toml’. Auto-detected from extension
    if not provided.
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> config = {
...     'profiles': {
...         'dev': {'backend': 'memory'},
...         'prod': {'backend': 'chroma', 'persist_directory': './data'}
...     }
... }
>>> save_config(config, 'vd.yaml')
```

### vd.search_similar_to_document(collection, doc_id, `*`, limit=10, exclude_self=True, filter=None, \*\*kwargs)

Find documents similar to a specific document.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to search
  * **doc_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ID of the reference document
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of similar documents to return
  * **exclude_self** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to exclude the reference document from results
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Metadata filter
  * **\*\*kwargs** – Additional search options
* **Yields:**
  *dict* – Search results
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> similar = vd.search_similar_to_document(docs, 'doc1', limit=5)
```

### vd.setup_guide(backend)

Return a full, copy-pasteable setup playbook for `backend`.

Covers: the pip install, a Docker one-liner for server backends, the
environment variables for managed backends, a verify command, and the
relevant documentation links.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.skills_dir()

Return the path to the bundled AI-agent skills directory.

* **Return type:**
  [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)

### vd.text_only(result)

Egress: keep only the text. `>>> text_only({'text': 'hi'})` -> `'hi'`.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.to_datetime(ts)

Coerce a timestamp-like value into a tz-aware UTC `datetime`.

Accepts ISO-8601 strings (with or without timezone), date-only strings
(`"2025-03-13"`), epoch seconds (int or float), and `datetime` objects.
Naive datetimes / strings are assumed UTC.

```pycon
>>> to_datetime('2025-03-13T09:00:00').isoformat()
'2025-03-13T09:00:00+00:00'
>>> to_datetime('2025-03-13').isoformat()
'2025-03-13T00:00:00+00:00'
>>> to_datetime(1741856400).isoformat()
'2025-03-13T09:00:00+00:00'
>>> to_datetime('2025-03-13T10:00:00+01:00').isoformat()
'2025-03-13T09:00:00+00:00'
```

* **Return type:**
  [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)

### vd.to_iso(ts)

ISO-8601 (UTC) string suitable for cross-backend metadata storage.

```pycon
>>> to_iso('2025-03-13T09:00:00')
'2025-03-13T09:00:00+00:00'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.truncate_text(text, max_length, `*`, suffix='...')

Truncate text to maximum length.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to truncate
  * **max_length** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Maximum length
  * **suffix** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Suffix to add to truncated text
* **Returns:**
  Truncated text
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> truncate_text("This is a long text", 10)
'This is...'
```

### vd.validate_collection(collection)

Validate collection integrity and identify issues.

* **Parameters:**
  **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to validate
* **Returns:**
  Validation report with:
  - valid: Whether collection is valid
  - issues: List of issue descriptions
  - warnings: List of warning messages
  - stats: Basic stats
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> report = vd.validate_collection(docs)
>>> print(report['valid'])
True
```

### vd.validate_filter(filter, `*`, supported=frozenset({'$and', '$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$not', '$or', '$regex', '$startswith'}))

Walk `filter` and raise [`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError) on any
operator that is unknown or not in `supported`.

Backends that translate the canonical filter to a native query call this
with their own (possibly narrower) `supported` subset, so callers get a
clear `vd` error up front instead of an opaque backend error later.

* **Parameters:**
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – A filter in the canonical `vd` dialect. `None` / empty is valid.
  * **supported** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – The operator subset to allow. Defaults to every operator the language
    defines.
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> validate_filter({'year': {'$gte': 2020}})            # ok, returns None
>>> validate_filter({'a': {'$like': 'x%'}})                # not in the language
Traceback (most recent call last):
    ...
vd.base.UnsupportedFilterError: Unknown filter operator '$like'. ...
>>> validate_filter({'a': {'$exists': True}}, supported={'$eq'})
Traceback (most recent call last):
    ...
vd.base.UnsupportedFilterError: Filter operator '$exists' is not supported ...
```

### Modules

| [`analytics`](_autosummary/vd.analytics.html.md#module-vd.analytics)       | Analytics and statistics for vd collections.                                                                              |
|--------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| [`asynchronous`](_autosummary/vd.asynchronous.html.md#module-vd.asynchronous) | Async support for `vd`: universal wrapper + opt-in native implementations.                                                |
| [`backends`](_autosummary/vd.backends.html.md#module-vd.backends)         | Backend adapters for the vector databases `vd` supports.                                                                  |
| [`base`](_autosummary/vd.base.html.md#module-vd.base)                 | Core contracts, data model, and abstract bases for the `vd` vectorDB facade.                                              |
| [`cli`](_autosummary/vd.cli.html.md#module-vd.cli)                   | Command-line interface for vd.                                                                                            |
| [`config`](_autosummary/vd.config.html.md#module-vd.config)             | Configuration management for vd.                                                                                          |
| [`filters`](_autosummary/vd.filters.html.md#module-vd.filters)           | The canonical metadata-filter language for `vd`.                                                                          |
| [`health`](_autosummary/vd.health.html.md#module-vd.health)             | Health check and validation utilities for vd.                                                                             |
| [`io`](_autosummary/vd.io.html.md#module-vd.io)                     | Import/export utilities for vd collections.                                                                               |
| [`migration`](_autosummary/vd.migration.html.md#module-vd.migration)       | Migration utilities for moving data between backends.                                                                     |
| [`requirements`](_autosummary/vd.requirements.html.md#module-vd.requirements) | Setup assistance: turning provider metadata into actionable diagnostics.                                                  |
| [`search`](_autosummary/vd.search.html.md#module-vd.search)             | Advanced search utilities for vd.                                                                                         |
| [`text`](_autosummary/vd.text.html.md#module-vd.text)                 | Text preprocessing and chunking utilities for vd.                                                                         |
| [`time_indexed`](_autosummary/vd.time_indexed.html.md#module-vd.time_indexed) | Time-indexed vector collection wrapper.                                                                                   |
| [`util`](_autosummary/vd.util.html.md#module-vd.util)                 | The backend registry, the [`connect()`](_autosummary/vd.html.md#vd.connect) factory, and small shared utilities. |


# _autosummary/vd.analytics.html.md

# vd.analytics

Analytics and statistics for vd collections.

Provides functions to analyze collections, find duplicates, compute statistics,
and gain insights into your vector database.

### Functions

| [`collection_stats`](_autosummary/vd.analytics.html.md#vd.analytics.collection_stats)(collection)                      | Compute comprehensive statistics for a collection.            |
|----------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| [`find_duplicates`](_autosummary/vd.analytics.html.md#vd.analytics.find_duplicates)(collection, \*[, threshold, ...]) | Find near-duplicate documents in a collection.                |
| [`find_outliers`](_autosummary/vd.analytics.html.md#vd.analytics.find_outliers)(collection, \*[, n_neighbors, ...]) | Find outlier documents (those dissimilar to their neighbors). |
| [`metadata_distribution`](_autosummary/vd.analytics.html.md#vd.analytics.metadata_distribution)(collection, field, \*)      | Get the distribution of values for a metadata field.          |
| [`sample_collection`](_autosummary/vd.analytics.html.md#vd.analytics.sample_collection)(collection, n, \*[, ...])       | Sample document IDs from a collection.                        |
| [`validate_collection`](_autosummary/vd.analytics.html.md#vd.analytics.validate_collection)(collection)                   | Validate collection integrity and identify issues.            |

### vd.analytics.collection_stats(collection)

Compute comprehensive statistics for a collection.

* **Parameters:**
  **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to analyze
* **Returns:**
  Statistics including:
  - total_documents: Number of documents
  - avg_text_length: Average text length in characters
  - min_text_length: Minimum text length
  - max_text_length: Maximum text length
  - total_chars: Total characters across all documents
  - metadata_fields: Set of all metadata fields used
  - metadata_field_counts: Count of documents with each metadata field
  - embedding_dimension: Dimension of embeddings (if available)
  - has_vectors: Number of documents with vectors
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> docs['doc1'] = ("Hello", {'category': 'greeting'})
>>> stats = vd.collection_stats(docs)
>>> print(stats['total_documents'])
1
```

### vd.analytics.find_duplicates(collection, `*`, threshold=0.95, method='cosine')

Find near-duplicate documents in a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to analyze
  * **threshold** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Similarity threshold above which documents are considered duplicates
  * **method** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Similarity method: ‘cosine’ or ‘exact’
* **Returns:**
  List of (doc_id1, doc_id2, similarity) tuples for duplicates
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> docs['doc1'] = "Hello world"
>>> docs['doc2'] = "Hello world"
>>> duplicates = vd.find_duplicates(docs)
>>> len(duplicates) > 0
True
```

### vd.analytics.find_outliers(collection, `*`, n_neighbors=5, threshold=0.3)

Find outlier documents (those dissimilar to their neighbors).

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to analyze
  * **n_neighbors** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of neighbors to consider
  * **threshold** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Average similarity threshold below which a document is an outlier
* **Returns:**
  List of (doc_id, avg_similarity) for outliers
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> # Add some documents...
>>> outliers = vd.find_outliers(docs)
```

### vd.analytics.metadata_distribution(collection, field, `*`, top_n=None)

Get the distribution of values for a metadata field.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to analyze
  * **field** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Metadata field name
  * **top_n** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – If specified, return only the top N most common values
* **Returns:**
  Mapping of field values to their counts
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any), [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> docs['doc1'] = ("Hello", {'category': 'A'})
>>> docs['doc2'] = ("World", {'category': 'A'})
>>> docs['doc3'] = ("Test", {'category': 'B'})
>>> dist = vd.metadata_distribution(docs, 'category')
>>> print(dist)
{'A': 2, 'B': 1}
```

### vd.analytics.sample_collection(collection, n, `*`, method='random', seed=None)

Sample document IDs from a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to sample from
  * **n** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of documents to sample
  * **method** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Sampling method: ‘random’, ‘first’, ‘diverse’
  * **seed** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Random seed for reproducibility
* **Returns:**
  Sampled document IDs
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> # Add 100 documents...
>>> sample = vd.sample_collection(docs, 10, method='random')
>>> len(sample)
10
```

### vd.analytics.validate_collection(collection)

Validate collection integrity and identify issues.

* **Parameters:**
  **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to validate
* **Returns:**
  Validation report with:
  - valid: Whether collection is valid
  - issues: List of issue descriptions
  - warnings: List of warning messages
  - stats: Basic stats
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> report = vd.validate_collection(docs)
>>> print(report['valid'])
True
```


# _autosummary/vd.asynchronous.html.md

# vd.asynchronous

Async support for `vd`: universal wrapper + opt-in native implementations.

This module gives every `vd` backend an `async`/`await` surface day one,
without forking the adapter hierarchy. Three pieces:

- [`AsyncCollectionWrapper`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncCollectionWrapper) / [`AsyncClientWrapper`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncClientWrapper) —
  thin adapters that take any sync [`vd.Collection`](_autosummary/vd.html.md#vd.Collection) / [`vd.Client`](_autosummary/vd.html.md#vd.Client)
  and dispatch every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread). This is the
  **universal fallback**: every backend works through it.
- [`AsyncAbstractCollection`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection) / [`AsyncAbstractClient`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient) — bases for
  **native** async adapters, which do real non-blocking I/O through a
  backend’s own async SDK. A backend implements a few `async` raw
  primitives and registers its client with [`register_async_backend()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.register_async_backend).
  Native today: `qdrant` against a server (`url=`), on
  `qdrant_client.AsyncQdrantClient`.
- [`connect_async()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.connect_async) — the entry point. Mirrors [`vd.connect()`](_autosummary/vd.html.md#vd.connect). It
  returns the backend’s registered native client when there is one, and the
  wrapper otherwise (or when called with `native=False`).

The asyncio.to_thread wrapper does **not** make I/O non-blocking — it moves
blocking calls off the event loop onto a worker thread. For real
non-blocking I/O against a network backend, use a client whose
`native_async` attribute is `True` (see [`vd.SupportsNativeAsync`](_autosummary/vd.html.md#vd.SupportsNativeAsync)).

The module name is `vd.asynchronous` (not `vd.async`) because `async`
is a Python keyword.

### Functions

| [`register_async_backend`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.register_async_backend)(name[, factory])           | Register a native async client factory for backend `name`.                                             |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| [`list_async_backends`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.list_async_backends)()                             | Return the names of backends with a registered native async client.                                    |
| [`connect_async`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.connect_async)(backend, \*[, native])              | Async sibling of [`vd.connect()`](_autosummary/vd.html.md#vd.connect).             |
| [`hybrid_search_async`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.hybrid_search_async)(collection, query, \*[, ...]) | Async sibling of [`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search). |

### Classes

| [`AsyncCollectionWrapper`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncCollectionWrapper)(sync_collection)   | Adapt a sync [`Collection`](_autosummary/vd.html.md#vd.Collection) to the [`AsyncCollection`](_autosummary/vd.html.md#vd.AsyncCollection) contract by dispatching every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread).   |
|--------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`AsyncClientWrapper`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncClientWrapper)(sync_client)           | Adapt a sync [`Client`](_autosummary/vd.html.md#vd.Client) to the [`AsyncClient`](_autosummary/vd.html.md#vd.AsyncClient) contract by dispatching every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread).                   |
| [`AsyncAbstractCollection`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection)()                 | Base class for **native** async collections (the async sibling of [`vd.AbstractCollection`](_autosummary/vd.html.md#vd.AbstractCollection)).                                                                                                                                                            |
| [`AsyncAbstractClient`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient)(\*[, embedder])       | Base class for **native** async clients (the async sibling of [`vd.AbstractClient`](_autosummary/vd.html.md#vd.AbstractClient)).                                                                                                                                                                        |
| [`SupportsHybrid`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.SupportsHybrid)(\*args, \*\*kwargs)        | A collection that supports native hybrid (dense + lexical) search.                                                                                                                                                                                                                                                          |

### *class* vd.asynchronous.AsyncAbstractClient(`*`, embedder=None, \*\*config)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Base class for **native** async clients (the async sibling of
[`vd.AbstractClient`](_autosummary/vd.html.md#vd.AbstractClient)).

A backend implements [`create_collection()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient.create_collection), [`get_collection()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient.get_collection),
[`delete_collection()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient.delete_collection) and [`list_collections()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient.list_collections) as coroutines /
async generators; [`get_or_create_collection()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient.get_or_create_collection), the `client` escape
hatch, [`close()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient.close) and `async with` support come for free. Register
the class with [`register_async_backend()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.register_async_backend) so [`connect_async()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.connect_async)
returns it.

* **Parameters:**
  * **embedder** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – A `text -> vector` function handed to every collection.
  * **\*\*config** – Backend-specific connection configuration.

#### backend_name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= ''*

The registry name of this backend (set by [`register_async_backend()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.register_async_backend)).

#### *property* client *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The raw async backend client — a supported, documented escape hatch.

#### *async* close()

Release backend resources (closes the raw client if it can).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod async* create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection; raise `ValueError` if it exists.

* **Return type:**
  [`AsyncAbstractCollection`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection)

#### *abstractmethod async* delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod async* get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`AsyncAbstractCollection`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection)

#### *async* get_or_create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Return collection `name`, creating it if missing.

* **Return type:**
  [`AsyncAbstractCollection`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection)

#### *abstractmethod* list_collections()

Async-iterate collection names.

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### native_async *: [bool](https://docs.python.org/3/builtins/functions.html#bool)* *= True*

Real non-blocking I/O through the backend’s async SDK.

### *class* vd.asynchronous.AsyncAbstractCollection

Bases: `_CollectionPolicy`

Base class for **native** async collections (the async sibling of
[`vd.AbstractCollection`](_autosummary/vd.html.md#vd.AbstractCollection)).

A backend subclasses this and implements `async` raw primitives; the
user-facing [`AsyncCollection`](_autosummary/vd.html.md#vd.AsyncCollection) surface is provided here, with
the same input coercion, embedding, dimension checks, filter validation
and `egress` handling as the sync base (both share one policy mixin).

## Subclass responsibilities (async raw primitives)

`async _write_many(docs)`
: Upsert documents; each `vector` is set and dimension-checked.

`async _read(key) -> Document`
: Fetch one document; raise `KeyError` if absent.

`async _drop(key)`
: Delete one document; raise `KeyError` if absent.

`_keys() -> AsyncIterator[str]`
: An async generator of document ids.

`async _count() -> int`
: Number of documents.

`async _query(vector, *, limit, filter, **kwargs) -> list[SearchResult]`
: Raw nearest-neighbor search; `filter` is the canonical AST.

#### *async* add_documents(documents, `*`, batch_size=100)

Batch upsert — mirrors [`vd.AbstractCollection.add_documents()`](_autosummary/vd.html.md#vd.AbstractCollection.add_documents).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* count()

Return the number of documents.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### *async* delete(key)

Delete a document; raises `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* get(key)

Fetch one document; raises `KeyError` if absent.

* **Return type:**
  [`Document`](_autosummary/vd.base.html.md#vd.base.Document)

#### *async* keys()

Yield document ids.

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### *property* native *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The raw backend handle (escape hatch), or `None`.

#### native_async *: [bool](https://docs.python.org/3/builtins/functions.html#bool)* *= True*

Real non-blocking I/O through the backend’s async SDK.

#### *async* search(query, `*`, limit=10, filter=None, egress=None, \*\*kwargs)

Yield the `limit` documents most similar to `query`.

Same contract as [`vd.AbstractCollection.search()`](_autosummary/vd.html.md#vd.AbstractCollection.search).

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

#### *async* set(key, value)

Insert or replace a document (idempotent upsert).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### supported_filter_operators *: [frozenset](https://docs.python.org/3/builtins/stdtypes.html#frozenset)* *= frozenset({'$and', '$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$not', '$or', '$regex', '$startswith'})*

the full language.
Adapters narrow this; [`search()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractCollection.search) validates against it.

* **Type:**
  Filter operators this backend can honor. Default

#### *async* upsert(document)

Insert or replace `document`.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* vd.asynchronous.AsyncClientWrapper(sync_client)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Adapt a sync [`Client`](_autosummary/vd.html.md#vd.Client) to the [`AsyncClient`](_autosummary/vd.html.md#vd.AsyncClient)
contract by dispatching every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread).

Use [`connect_async()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.connect_async) rather than instantiating this directly.

* **Parameters:**
  **sync_client** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – A live [`Client`](_autosummary/vd.html.md#vd.Client) (typically obtained from [`vd.connect()`](_autosummary/vd.html.md#vd.connect)).

#### native_async

Always `False` for this wrapper.

* **Type:**
  [*bool*](https://docs.python.org/3/builtins/functions.html#bool)

#### *property* client *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

Pass through to the wrapped client’s `client`.

#### *async* close()

Release backend resources. Calls `close()` on the sync client if present.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection; raise `ValueError` if it exists.

* **Return type:**
  [`AsyncCollection`](_autosummary/vd.base.html.md#vd.base.AsyncCollection)

#### *async* delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`AsyncCollection`](_autosummary/vd.base.html.md#vd.base.AsyncCollection)

#### *async* get_or_create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Return collection `name`, creating it if missing.

* **Return type:**
  [`AsyncCollection`](_autosummary/vd.base.html.md#vd.base.AsyncCollection)

#### *async* list_collections()

Yield collection names.

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### *property* sync *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The underlying sync [`Client`](_autosummary/vd.html.md#vd.Client) — a documented escape hatch.

### *class* vd.asynchronous.AsyncCollectionWrapper(sync_collection)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Adapt a sync [`Collection`](_autosummary/vd.html.md#vd.Collection) to the [`AsyncCollection`](_autosummary/vd.html.md#vd.AsyncCollection)
contract by dispatching every method to [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread).

Use [`connect_async()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.connect_async) rather than instantiating this directly — it
will pick this wrapper or a native async adapter as appropriate.

* **Parameters:**
  **::** (*sync_collection*) – A live [`Collection`](_autosummary/vd.html.md#vd.Collection) (typically obtained from a
  [`Client`](_autosummary/vd.html.md#vd.Client)).

#### native_async

Always `False` for this wrapper. The wrapper still satisfies
[`SupportsNativeAsync`](_autosummary/vd.html.md#vd.SupportsNativeAsync) structurally (the attribute is
present), but the boolean tells callers that I/O is happening in a
thread pool rather than on the event loop. Prefer a native
implementation for high-concurrency workloads.

* **Type:**
  [*bool*](https://docs.python.org/3/builtins/functions.html#bool)

#### *async* add_documents(documents, `*`, batch_size=100)

Batch upsert — mirrors [`add_documents()`](_autosummary/vd.html.md#vd.AbstractCollection.add_documents).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* count()

Return the number of documents.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### *async* delete(key)

Delete a document; raises `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *async* get(key)

Fetch one document; raises `KeyError` if absent.

* **Return type:**
  [`Document`](_autosummary/vd.base.html.md#vd.base.Document)

#### *async* keys()

Yield document ids.

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### *property* native *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

Pass through to the wrapped collection’s `native`.

#### native_async *: [bool](https://docs.python.org/3/builtins/functions.html#bool)* *= False*

This wrapper offloads to a thread pool; it doesn’t do non-blocking I/O.

#### *async* search(query, `*`, limit=10, filter=None, egress=None, \*\*kwargs)

Yield the `limit` documents most similar to `query`.

The underlying search runs once on a worker thread; results stream
from memory. (Most backends’ sync `search` already returns a list
or a fully-realized iterator under the hood.)

* **Return type:**
  [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

#### *async* set(key, value)

Insert or replace a document (idempotent upsert).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* sync *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The underlying sync [`Collection`](_autosummary/vd.html.md#vd.Collection) — a documented escape hatch.

#### *async* upsert(document)

Insert or replace `document`.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* vd.asynchronous.SupportsHybrid(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A collection that supports native hybrid (dense + lexical) search.

Hybrid search has no syntactic convergence across vector databases, so it
is an opt-in capability, never baseline. Prefer the top-level
[`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search) — it dispatches to this protocol when the
collection implements it and falls back to a pure-Python BM25 + RRF
fusion otherwise. Feature-discover directly only when you specifically
need to refuse the fallback path:

```default
if isinstance(collection, SupportsHybrid):
    hits = collection.hybrid_search("query text", limit=20)
```

The portable contract is **Reciprocal Rank Fusion** (every native backend
supports it). Weighted-blend (`alpha`) and other backend-specific
fusion variants are accepted via `**kwargs` and documented per adapter
— they are not portable across backends.

* **Parameters:**
  * **query** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *or* [*list*](https://docs.python.org/3/builtins/stdtypes.html#list) *[*[*float*](https://docs.python.org/3/builtins/functions.html#float) *]*) – Query text (embedded via the collection’s embedder if configured)
    or a pre-computed query vector for the dense side.
  * **query_text** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *,* *optional*) – Explicit text for the lexical side. Defaults to `query` when
    `query` is a string. **Required** when `query` is a vector.
  * **limit** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – Number of fused results to return.
  * **filter** ([*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict) *,* *optional*) – Canonical `vd` metadata filter applied to both sub-searches.
  * **k_dense** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – How many results to fetch from each sub-search before fusion.
    Both default to `max(4 * limit, 50)`. Widen for higher recall.
  * **k_lexical** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – How many results to fetch from each sub-search before fusion.
    Both default to `max(4 * limit, 50)`. Widen for higher recall.
  * **rrf_k** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – Reciprocal Rank Fusion constant (typically 60).
  * **egress** (*callable* *,* *optional*) – Transform applied to each fused result before it is yielded.
  * **\*\*kwargs** – Backend-specific knobs (e.g. `alpha=0.7` on weaviate,
    `ranker="weighted"` on milvus). Documented per adapter.

### *async* vd.asynchronous.connect_async(backend, `*`, native=True, \*\*kwargs)

Async sibling of [`vd.connect()`](_autosummary/vd.html.md#vd.connect).

Returns an [`AsyncClient`](_autosummary/vd.html.md#vd.AsyncClient). When the backend has a native async
client (see [`list_async_backends()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.list_async_backends); today `qdrant`), its registered
factory decides: it may return a native client doing real non-blocking
I/O (qdrant with `url=`) or the wrapper (embedded qdrant, whose async
client would block the loop). Every other backend goes
through the universal [`AsyncClientWrapper`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncClientWrapper), built on
[`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread). Check `client.native_async` to tell them
apart.

* **Parameters:**
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Backend name — same vocabulary as [`vd.connect()`](_autosummary/vd.html.md#vd.connect).
  * **native** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Use the backend’s native async client when one is registered
    (default). `False` forces the `to_thread` wrapper around the
    sync adapter.
  * **\*\*kwargs** – Forwarded to the native client’s constructor, or to
    [`vd.connect()`](_autosummary/vd.html.md#vd.connect) for the wrapper. Both take the same arguments
    (`embedder`, `url`, `path`, …).
* **Returns:**
  A live async client. `await` once at session start:
  ```default
  client = await vd.connect_async("memory")
  ```
* **Return type:**
  [`AsyncClient`](_autosummary/vd.base.html.md#vd.base.AsyncClient)

### Examples

```pycon
>>> import asyncio, vd
>>> async def go():
...     client = await vd.connect_async("memory")
...     col = await client.create_collection("docs", dimension=2)
...     await col.set("a", vd.Document(id="a", text="x", vector=[1.0, 0.0]))
...     return await col.count()
>>> asyncio.run(go())
1
```

### *async* vd.asynchronous.hybrid_search_async(collection, query, `*`, query_text=None, limit=10, filter=None, k_dense=None, k_lexical=None, rrf_k=60, lexical_search=None, egress=None, \*\*kwargs)

Async sibling of [`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search).

For a wrapped sync collection, runs [`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search) (native
hybrid if the backend has it, else the client-side BM25 + RRF fallback)
on a worker thread. For a native async collection it awaits the
collection’s own `hybrid_search` if it has one, and otherwise fuses the
collection’s async dense search with a client-side BM25 scan (O(N): it
reads every document) via RRF. On a native collection, an `async def`
`lexical_search` receives the async collection; a sync one receives a
materialized `{id: Document}` dict (every document is read per call)
and runs on a worker thread. Either way the awaitable + async iterator
interface stays uniform.

Parameters mirror [`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search) exactly; see that function for
the full docs.

* **Yields:**
  *dict* – Fused result dicts.
* **Return type:**
  [*AsyncIterator*](https://docs.python.org/3/library/typing.html#typing.AsyncIterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import asyncio, vd
>>> async def go():
...     client = await vd.connect_async("memory")
...     col = await client.create_collection("docs", dimension=2)
...     await col.set("a", vd.Document(id="a", text="cats",
...                                    vector=[1.0, 0.0]))
...     await col.set("b", vd.Document(id="b", text="dogs",
...                                    vector=[0.0, 1.0]))
...     hits = []
...     async for h in vd.hybrid_search_async(col, [0.9, 0.1],
...                                           query_text="cats", limit=1):
...         hits.append(h["id"])
...     return hits
>>> asyncio.run(go())
['a']
```

### vd.asynchronous.list_async_backends()

Return the names of backends with a registered native async client.

Every other backend still works with [`connect_async()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.connect_async), through the
universal `to_thread` wrapper. Imports every installed adapter first (adapters
register lazily, and a native async client registers with its adapter).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### vd.asynchronous.register_async_backend(name, factory=None)

Register a native async client factory for backend `name`.

Use as a class decorator on an [`AsyncAbstractClient`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.AsyncAbstractClient) subclass, or
call it with a `factory` (a class or a function, sync or `async`,
taking the [`connect_async()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.connect_async) keyword arguments). Once registered,
[`connect_async()`](_autosummary/vd.asynchronous.html.md#vd.asynchronous.connect_async) returns the factory’s client instead of the
`to_thread` wrapper.

### Examples

```pycon
>>> @register_async_backend('example')
... class ExampleAsyncClient(AsyncAbstractClient):
...     ...
```


# _autosummary/vd.backends.html.md

# vd.backends

Backend adapters for the vector databases `vd` supports.

Adapters are registered **lazily**: `import vd` imports only the always-available
`memory` adapter, because importing every installed client SDK (chromadb, lancedb,
…) costs seconds. An adapter module is imported the first time its backend is
resolved by name ([`vd.connect()`](_autosummary/vd.html.md#vd.connect), [`vd.util.get_backend()`](_autosummary/vd.util.html.md#vd.util.get_backend),
[`vd.connect_async()`](_autosummary/vd.html.md#vd.connect_async)), or all at once by [`load_all()`](_autosummary/vd.backends.html.md#vd.backends.load_all), which
[`vd.list_backends()`](_autosummary/vd.html.md#vd.list_backends) and [`vd.list_async_backends()`](_autosummary/vd.html.md#vd.list_async_backends) call. Each adapter lives
in its own module and registers itself with the [`register_backend()`](_autosummary/vd.util.html.md#vd.util.register_backend)
decorator; a module whose third-party client is not installed fails to import and
is skipped silently, so that backend does not appear in [`vd.list_backends()`](_autosummary/vd.html.md#vd.list_backends).

### Module Attributes

| [`BACKEND_MODULES`](_autosummary/vd.backends.html.md#vd.backends.BACKEND_MODULES)   | Every backend module vd ships; the module's name is the backend's name.   |
|--------------------------------------------------------------------|---------------------------------------------------------------------------|

### Functions

| [`load`](_autosummary/vd.backends.html.md#vd.backends.load)(name)   | Import the adapter module for backend `name`; whether it is now available.                     |
|---------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| [`load_all`](_autosummary/vd.backends.html.md#vd.backends.load_all)()   | Import every adapter module whose client library is installed (the old import-time behaviour). |

### vd.backends.BACKEND_MODULES *= ('memory', 'chroma', 'faiss', 'sqlite_vec', 'duckdb', 'lancedb', 'qdrant', 'pgvector', 'pinecone', 'weaviate', 'milvus', 'redis', 'elasticsearch', 'mongodb', 'turbopuffer')*

Every backend module vd ships; the module’s name is the backend’s name.

### vd.backends.load(name)

Import the adapter module for backend `name`; whether it is now available.

`False` for a name that is not a shipped adapter and for one whose third-party
client is not installed (the module then fails to import and is skipped). A
name someone already registered (`register_backend`) is left alone, so a
user’s own adapter is never replaced by the shipped one (vd#62). Thread-safe:
imports are serialised.

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### vd.backends.load_all()

Import every adapter module whose client library is installed (the old import-time behaviour).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Modules

| [`memory`](_autosummary/vd.backends.memory.html.md#module-vd.backends.memory)   | In-memory backend — the reference adapter.   |
|-------------------------------------------------------------------------------------|----------------------------------------------|


# _autosummary/vd.backends.memory.html.md

# vd.backends.memory

In-memory backend — the reference adapter.

Stores documents in a plain `dict` and answers queries with brute-force
similarity in pure Python. Always available (no third-party dependency), and
the canonical example of how a backend implements the small set of raw
primitives that [`AbstractCollection`](_autosummary/vd.base.html.md#vd.base.AbstractCollection) builds on. Use it for
tests, notebooks, and corpora small enough that an ANN index is overkill.

### Classes

| [`MemoryClient`](_autosummary/vd.backends.memory.html.md#vd.backends.memory.MemoryClient)(\*[, embedder])                | In-memory vector database client.                           |
|----------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| [`MemoryCollection`](_autosummary/vd.backends.memory.html.md#vd.backends.memory.MemoryCollection)(name, \*[, embedder, ...]) | A collection backed by an in-process `dict[str, Document]`. |

### *class* vd.backends.memory.MemoryClient(`*`, embedder=None, \*\*config)

Bases: [`AbstractClient`](_autosummary/vd.base.html.md#vd.base.AbstractClient)

In-memory vector database client.

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> col = client.create_collection('docs')
>>> col['a'] = vd.Document(id='a', text='cat', vector=[1.0, 0.0])
>>> col['b'] = vd.Document(id='b', text='dog', vector=[0.0, 1.0])
>>> [r['id'] for r in col.search([0.9, 0.1], limit=1)]
['a']
```

#### backend_name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= 'memory'*

The registry name of this backend (e.g. `"chroma"`). Adapters set it.

#### create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Collection name.
  * **dimension** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Vector dimension. May be `None` for backends that can infer it
    from the first written vector; required up front by backends that
    cannot.
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric: `"cosine"`, `"dot"`, or `"l2"`.
  * **\*\*index_config** – Backend-specific index tuning (HNSW `M`/`ef`, IVF `nlist`, …).
    Documented per adapter; never abstracted into a common enum.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If a collection of that name already exists.
* **Return type:**
  [`MemoryCollection`](_autosummary/vd.backends.memory.html.md#vd.backends.memory.MemoryCollection)

#### delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`MemoryCollection`](_autosummary/vd.backends.memory.html.md#vd.backends.memory.MemoryCollection)

#### list_collections()

Iterate collection names.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### *class* vd.backends.memory.MemoryCollection(name, `*`, embedder=None, dimension=None, metric='cosine')

Bases: [`AbstractCollection`](_autosummary/vd.base.html.md#vd.base.AbstractCollection)

A collection backed by an in-process `dict[str, Document]`.

#### *property* native *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Document](_autosummary/vd.base.html.md#vd.base.Document)]*

The raw `dict[str, Document]` backing this collection (escape hatch).

#### supported_filter_operators *: [frozenset](https://docs.python.org/3/builtins/stdtypes.html#frozenset)* *= frozenset({'$and', '$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$not', '$or', '$regex', '$startswith'})*

the full language.
Adapters narrow this; `search()` validates against it.

* **Type:**
  Filter operators this backend can honor. Default


# _autosummary/vd.base.html.md

# vd.base

Core contracts, data model, and abstract bases for the `vd` vectorDB facade.

`vd` is a facade over vector databases. This module is the single source of
truth for the contract every backend adapter satisfies and that all of `vd`’s
higher-level tooling (search, io, migration, analytics, …) is written against.

The contract, smallest-first:

- [`Document`](_autosummary/vd.base.html.md#vd.base.Document) — the unit stored in a collection: `id`, `text`,
  `vector`, `metadata`.
- [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection) — a `MutableMapping[str, Document]` *plus* a
  [`search()`](_autosummary/vd.base.html.md#vd.base.Collection.search) method. This is the one retrieval extension.
- [`Client`](_autosummary/vd.base.html.md#vd.base.Client) — a `Mapping[str, Collection]`: a live connection to one
  backend, through which collections are created, fetched, and dropped.
- [`AbstractCollection`](_autosummary/vd.base.html.md#vd.base.AbstractCollection) / [`AbstractClient`](_autosummary/vd.base.html.md#vd.base.AbstractClient) — adapter-author
  conveniences. A backend implements a handful of *raw primitives*; these bases
  supply everything users actually see (flexible inputs, optional text
  embedding, `egress` transforms, batch helpers, dimension checks) uniformly.

Embedding is deliberately **external**. `vd` stores and searches *vectors*;
turning text into vectors is another package’s job (e.g. `ef`). A
[`Client`](_autosummary/vd.base.html.md#vd.base.Client) may be handed an optional `embedder` callable purely as a
convenience, so `collection["k"] = "some text"` and
`collection.search("query text")` work. With no embedder configured those
text forms raise [`EmbeddingRequiredError`](_autosummary/vd.base.html.md#vd.base.EmbeddingRequiredError), and the caller must pass
[`Document`](_autosummary/vd.base.html.md#vd.base.Document) objects (or pre-computed vectors) directly.

### Module Attributes

| [`DocumentInput`](_autosummary/vd.base.html.md#vd.base.DocumentInput)   | A document may be supplied to batch operations in several flexible shapes.   |
|------------------------------------------------------------------|------------------------------------------------------------------------------|
| [`METRICS`](_autosummary/vd.base.html.md#vd.base.METRICS)         | Distance metrics the facade understands.                                     |

### Classes

| [`AbstractClient`](_autosummary/vd.base.html.md#vd.base.AbstractClient)(\*[, embedder])          | Base class implementing the [`Client`](_autosummary/vd.base.html.md#vd.base.Client) contract for adapters.                                                                                                               |
|------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`AbstractCollection`](_autosummary/vd.base.html.md#vd.base.AbstractCollection)()                    | Base class implementing the [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection) contract for adapters.                                                                                                           |
| [`AsyncClient`](_autosummary/vd.base.html.md#vd.base.AsyncClient)(\*args, \*\*kwargs)         | The async sibling of [`Client`](_autosummary/vd.base.html.md#vd.base.Client).                                                                                                                                            |
| [`AsyncCollection`](_autosummary/vd.base.html.md#vd.base.AsyncCollection)(\*args, \*\*kwargs)     | The async sibling of [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection).                                                                                                                                        |
| [`Client`](_autosummary/vd.base.html.md#vd.base.Client)(\*args, \*\*kwargs)              | A live connection to one backend: `Mapping[str, Collection]`.                                                                                                                                                            |
| [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)(\*args, \*\*kwargs)          | A collection of documents: `MutableMapping[str, Document]` + `search`.                                                                                                                                                   |
| [`Document`](_autosummary/vd.base.html.md#vd.base.Document)(id[, text, vector, metadata])  | The unit stored in a [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection).                                                                                                                                        |
| [`SupportsBatch`](_autosummary/vd.base.html.md#vd.base.SupportsBatch)(\*args, \*\*kwargs)       | A collection that supports efficient batch insertion.                                                                                                                                                                    |
| [`SupportsHybrid`](_autosummary/vd.base.html.md#vd.base.SupportsHybrid)(\*args, \*\*kwargs)      | A collection that supports native hybrid (dense + lexical) search.                                                                                                                                                       |
| [`SupportsNativeAsync`](_autosummary/vd.base.html.md#vd.base.SupportsNativeAsync)(\*args, \*\*kwargs) | Marker protocol set on async clients/collections that use a backend's native async SDK rather than the universal [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread) wrapper. |

### Exceptions

| [`BackendNotInstalledError`](_autosummary/vd.base.html.md#vd.base.BackendNotInstalledError)   | Raised when a known backend's Python package is not installed.         |
|-----------------------------------------------------------------------------|------------------------------------------------------------------------|
| [`EmbeddingRequiredError`](_autosummary/vd.base.html.md#vd.base.EmbeddingRequiredError)     | Raised when text is given but no embedder is configured.               |
| [`StaticIndexError`](_autosummary/vd.base.html.md#vd.base.StaticIndexError)           | Raised on a write to a static (immutable) index.                       |
| [`UnsupportedCapabilityError`](_autosummary/vd.base.html.md#vd.base.UnsupportedCapabilityError) | Raised when an operation needs a capability the backend lacks.         |
| [`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError)     | Raised when a metadata filter uses an operator a backend cannot honor. |
| [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError)                    | Base class for every error `vd` raises on its own behalf.              |

### *class* vd.base.AbstractClient(`*`, embedder=None, \*\*config)

Bases: [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)

Base class implementing the [`Client`](_autosummary/vd.base.html.md#vd.base.Client) contract for adapters.

A [`Client`](_autosummary/vd.base.html.md#vd.base.Client) is a `Mapping[str, Collection]`. A backend subclasses
this and implements [`create_collection()`](_autosummary/vd.base.html.md#vd.base.AbstractClient.create_collection), [`get_collection()`](_autosummary/vd.base.html.md#vd.base.AbstractClient.get_collection),
[`delete_collection()`](_autosummary/vd.base.html.md#vd.base.AbstractClient.delete_collection), and [`list_collections()`](_autosummary/vd.base.html.md#vd.base.AbstractClient.list_collections); the mapping
behavior, the [`get_or_create_collection()`](_autosummary/vd.base.html.md#vd.base.AbstractClient.get_or_create_collection) convenience, the `client`
escape hatch, and context-manager support come for free.

* **Parameters:**
  * **embedder** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – A `text -> vector` function. Passed to every collection so text
    inputs are accepted as a convenience. `None` (the default) makes the
    client vector-only.
  * **\*\*config** – Backend-specific connection configuration.

#### backend_name *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)* *= ''*

The registry name of this backend (e.g. `"chroma"`). Adapters set it.

#### *property* client *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The raw backend client — a supported, documented escape hatch.

Drop to it for backend-specific operations the facade does not expose.
Returns `None` for backends with no external client object (e.g. the
in-memory backend).

#### close()

Release backend resources. Default no-op; adapters override as needed.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod* create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Collection name.
  * **dimension** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Vector dimension. May be `None` for backends that can infer it
    from the first written vector; required up front by backends that
    cannot.
  * **metric** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Distance metric: `"cosine"`, `"dot"`, or `"l2"`.
  * **\*\*index_config** – Backend-specific index tuning (HNSW `M`/`ef`, IVF `nlist`, …).
    Documented per adapter; never abstracted into a common enum.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If a collection of that name already exists.
* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### *abstractmethod* delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *abstractmethod* get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### get_or_create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Return the collection `name`, creating it if it does not exist.

The common idiom that every consumer otherwise re-implements as a
`try get_collection / except KeyError: create_collection`.

* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### *abstractmethod* list_collections()

Iterate collection names.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### *class* vd.base.AbstractCollection

Bases: `_CollectionPolicy`, [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

Base class implementing the [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection) contract for adapters.

A backend subclasses this and implements the *raw primitives* below;
everything users see is provided here, once, uniformly:

- flexible `__setitem__` inputs (text / tuple / [`Document`](_autosummary/vd.base.html.md#vd.base.Document)),
- optional text embedding when a `Document` arrives without a vector,
- text-query embedding in [`search()`](_autosummary/vd.base.html.md#vd.base.AbstractCollection.search),
- central filter validation against [`supported_filter_operators`](_autosummary/vd.base.html.md#vd.base.AbstractCollection.supported_filter_operators),
- `egress` result transforms,
- batch helpers ([`add_documents()`](_autosummary/vd.base.html.md#vd.base.AbstractCollection.add_documents), [`upsert()`](_autosummary/vd.base.html.md#vd.base.AbstractCollection.upsert)),
- eager dimension-mismatch detection.

## Subclass responsibilities (raw primitives)

`_write(doc)`
: Upsert one document. Its `vector` is guaranteed non-`None` and
  dimension-checked.

`_read(key) -> Document`
: Fetch one document; raise `KeyError` if absent.

`_drop(key)`
: Delete one document; raise `KeyError` if absent.

`_keys() -> Iterator[str]`
: Iterate document ids.

`_count() -> int`
: Number of documents.

`_query(vector, *, limit, filter, **kwargs) -> Iterable[SearchResult]`
: Raw nearest-neighbor search. `filter` is the canonical AST — the
  adapter translates it. Each result is a dict with at least `id`,
  `text`, `score`, `metadata`.

## Optional overrides

`_write_many(docs)`
: Efficient bulk upsert. Defaults to a loop over `_write`.

`native` (property)
: The raw backend collection handle (escape hatch).

#### add_documents(documents, `*`, batch_size=100)

Add many documents, embedding and writing them in batches.

Each item may be a string, a `(text, ...)` tuple, or a
[`Document`](_autosummary/vd.base.html.md#vd.base.Document) (see [`DocumentInput`](_autosummary/vd.base.html.md#vd.base.DocumentInput)). Items without an `id`
get a deterministic auto-generated one.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* native *: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*

The raw backend collection handle — a supported, documented escape hatch.

Use it to reach backend-specific features the facade does not expose,
rather than circumventing `vd`. Returns `None` if the adapter has
no distinct native object.

#### search(query, `*`, limit=10, filter=None, egress=None, \*\*kwargs)

Return the `limit` documents most similar to `query`.

* **Parameters:**
  * **query** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – Query text (embedded via the client’s `embedder`) or a
    pre-computed query vector.
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Maximum number of results.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Metadata filter in the canonical `vd` dialect (see
    [`vd.filters`](_autosummary/vd.filters.html.md#module-vd.filters)). Validated against this backend’s
    [`supported_filter_operators`](_autosummary/vd.base.html.md#vd.base.AbstractCollection.supported_filter_operators) before the query runs, so an
    unsupported operator fails with a clear [`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError).
  * **egress** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Transform applied to each result dict before it is yielded.
  * **\*\*kwargs** – Backend-specific search options, passed through to `_query`.
* **Yields:**
  *dict* – `{"id", "text", "score", "metadata"}` — or whatever `egress`
  returns. `score` is a higher-is-better, per-metric canonical
  similarity (see the “Score semantics” table at the top of
  [`vd.base`](_autosummary/vd.base.html.md#module-vd.base)): cosine in `[-1, 1]`, dot in `(-inf, +inf)`,
  l2 squashed to `(0, 1]`. Adapters whose backend returns a
  native combined-ranking score on a different scale (e.g.
  Elasticsearch, Atlas, Pinecone) document the deviation in
  their own docstring.
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

#### supported_filter_operators *: [frozenset](https://docs.python.org/3/builtins/stdtypes.html#frozenset)* *= frozenset({'$and', '$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$not', '$or', '$regex', '$startswith'})*

the full language.
Adapters narrow this; [`search()`](_autosummary/vd.base.html.md#vd.base.AbstractCollection.search) validates against it.

* **Type:**
  Filter operators this backend can honor. Default

#### upsert(document)

Insert or replace `document` (equivalent to `self[doc.id] = doc`).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### *class* vd.base.AsyncClient(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

The async sibling of [`Client`](_autosummary/vd.base.html.md#vd.base.Client).

Same operations — collection create / fetch / drop / list — exposed as
awaitables and async iterators. Construct via [`vd.connect_async()`](_autosummary/vd.html.md#vd.connect_async).

### *class* vd.base.AsyncCollection(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

The async sibling of [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection).

Same conceptual surface — storage + `search` — but every method is
awaitable and iterators are [`AsyncIterator`](https://docs.python.org/3/library/typing.html#typing.AsyncIterator). The mapping
interface is exposed as explicit `get` / `set` / `delete` / `keys`
/ `count` methods (the stdlib’s `MutableMapping` ABC has no async
counterpart; explicit methods are the Motor / aiopg convention).

Construct via [`vd.connect_async()`](_autosummary/vd.html.md#vd.connect_async); the universal
`AsyncCollectionWrapper` in [`vd.asynchronous`](_autosummary/vd.asynchronous.html.md#module-vd.asynchronous) adapts every
backend to this protocol by dispatching to the sync API through
[`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread). Backends with native async SDKs override the
wrapper and additionally satisfy [`SupportsNativeAsync`](_autosummary/vd.base.html.md#vd.base.SupportsNativeAsync).

### *exception* vd.base.BackendNotInstalledError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError), [`ImportError`](https://docs.python.org/3/builtins/exceptions.html#ImportError)

Raised when a known backend’s Python package is not installed.

Distinct from an *unknown* backend name (a plain `ValueError`): the
backend exists in `vd`’s provider registry, but its client library is
missing. The message carries the `pip install` command to fix it.

### *class* vd.base.Client(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A live connection to one backend: `Mapping[str, Collection]`.

Collections are created explicitly (so create-time parameters such as
`dimension` and `metric` can be supplied) and fetched either by
[`get_collection()`](_autosummary/vd.base.html.md#vd.base.Client.get_collection) or by mapping access `client[name]`.

#### create_collection(name, `*`, dimension=None, metric='cosine', \*\*index_config)

Create a new collection; raise `ValueError` if it exists.

* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### delete_collection(name)

Drop a collection; raise `KeyError` if absent.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### get_collection(name)

Return an existing collection; raise `KeyError` if absent.

* **Return type:**
  [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)

#### list_collections()

Iterate collection names.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### *class* vd.base.Collection(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A collection of documents: `MutableMapping[str, Document]` + `search`.

The mapping half is storage; [`search()`](_autosummary/vd.base.html.md#vd.base.Collection.search) is the single retrieval
extension. This minimal surface is everything `vd`’s tooling depends on.
Batch insertion is an *optional* capability — see [`SupportsBatch`](_autosummary/vd.base.html.md#vd.base.SupportsBatch).

#### search(query, `*`, limit=10, filter=None, egress=None, \*\*kwargs)

Return the `limit` documents most similar to `query`.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### *class* vd.base.Document(id, text='', vector=None, metadata=dict())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

The unit stored in a [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection).

* **Parameters:**
  * **id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Unique identifier; the key under which the document lives in a
    collection.
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The text content. May be empty for vector-first use cases where no
    text is associated with a vector.
  * **vector** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – The embedding. If `None` when written, the collection embeds
    `text` with its client’s `embedder` — or raises
    [`EmbeddingRequiredError`](_autosummary/vd.base.html.md#vd.base.EmbeddingRequiredError) if none is configured.
  * **metadata** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Arbitrary metadata, used for filtering and carried through search
    results.

### Examples

```pycon
>>> doc = Document(id="doc1", text="Hello world")
>>> doc.id, doc.text, doc.metadata
('doc1', 'Hello world', {})
>>> Document(id="v1", vector=[0.1, 0.2]).text
''
```

### vd.base.DocumentInput

A document may be supplied to batch operations in several flexible shapes.

alias of [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple) | [`Document`](_autosummary/vd.base.html.md#vd.base.Document)

### *exception* vd.base.EmbeddingRequiredError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError), [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

Raised when text is given but no embedder is configured.

`vd` operates on vectors. Passing raw text to `collection[key] = text`
or `collection.search(text)` only works when the [`Client`](_autosummary/vd.base.html.md#vd.base.Client) was
created with an `embedder`. Otherwise, pass a [`Document`](_autosummary/vd.base.html.md#vd.base.Document) with a
`vector` (or a pre-computed query vector) directly.

### vd.base.METRICS *= frozenset({'cosine', 'dot', 'l2'})*

Distance metrics the facade understands. Adapters map these to their own
spellings (e.g. `"l2"` -> Qdrant `Distance.EUCLID`).

### *exception* vd.base.StaticIndexError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError)

Raised on a write to a static (immutable) index.

Some backends — notably a plain FAISS flat index — build an index that
cannot accept incremental `__setitem__` / `__delitem__` after creation.
Such collections set `AbstractCollection.supports_incremental_writes`
to `False` and raise this on write. Callers branch on that flag *before*
triggering the error, and use the adapter’s documented `rebuild()` path.

### *class* vd.base.SupportsBatch(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A collection that supports efficient batch insertion.

`add_documents` and `upsert` are *not* part of the minimal
[`Collection`](_autosummary/vd.base.html.md#vd.base.Collection) contract. Every adapter built on
[`AbstractCollection`](_autosummary/vd.base.html.md#vd.base.AbstractCollection) happens to provide them, but generic code
should still feature-discover:

```default
if isinstance(collection, SupportsBatch):
    collection.add_documents(many_docs, batch_size=256)
```

### *class* vd.base.SupportsHybrid(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

A collection that supports native hybrid (dense + lexical) search.

Hybrid search has no syntactic convergence across vector databases, so it
is an opt-in capability, never baseline. Prefer the top-level
[`vd.hybrid_search()`](_autosummary/vd.html.md#vd.hybrid_search) — it dispatches to this protocol when the
collection implements it and falls back to a pure-Python BM25 + RRF
fusion otherwise. Feature-discover directly only when you specifically
need to refuse the fallback path:

```default
if isinstance(collection, SupportsHybrid):
    hits = collection.hybrid_search("query text", limit=20)
```

The portable contract is **Reciprocal Rank Fusion** (every native backend
supports it). Weighted-blend (`alpha`) and other backend-specific
fusion variants are accepted via `**kwargs` and documented per adapter
— they are not portable across backends.

* **Parameters:**
  * **query** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *or* [*list*](https://docs.python.org/3/builtins/stdtypes.html#list) *[*[*float*](https://docs.python.org/3/builtins/functions.html#float) *]*) – Query text (embedded via the collection’s embedder if configured)
    or a pre-computed query vector for the dense side.
  * **query_text** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str) *,* *optional*) – Explicit text for the lexical side. Defaults to `query` when
    `query` is a string. **Required** when `query` is a vector.
  * **limit** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – Number of fused results to return.
  * **filter** ([*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict) *,* *optional*) – Canonical `vd` metadata filter applied to both sub-searches.
  * **k_dense** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – How many results to fetch from each sub-search before fusion.
    Both default to `max(4 * limit, 50)`. Widen for higher recall.
  * **k_lexical** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – How many results to fetch from each sub-search before fusion.
    Both default to `max(4 * limit, 50)`. Widen for higher recall.
  * **rrf_k** ([*int*](https://docs.python.org/3/builtins/functions.html#int)) – Reciprocal Rank Fusion constant (typically 60).
  * **egress** (*callable* *,* *optional*) – Transform applied to each fused result before it is yielded.
  * **\*\*kwargs** – Backend-specific knobs (e.g. `alpha=0.7` on weaviate,
    `ranker="weighted"` on milvus). Documented per adapter.

### *class* vd.base.SupportsNativeAsync(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

Marker protocol set on async clients/collections that use a backend’s
native async SDK rather than the universal [`asyncio.to_thread()`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread)
wrapper.

Why care: in high-concurrency event-loop apps (FastAPI, Starlette, etc.),
a `to_thread`-wrapped backend still blocks a worker thread per request.
For real non-blocking I/O, prefer collections that satisfy this protocol.
The wrapper sets this attribute to `False`; native adapters set it to
`True`. `isinstance(c, SupportsNativeAsync)` matches both — check
`c.native_async` for the boolean.

### *exception* vd.base.UnsupportedCapabilityError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError), [`NotImplementedError`](https://docs.python.org/3/builtins/exceptions.html#NotImplementedError)

Raised when an operation needs a capability the backend lacks.

Prefer feature-discovery — `isinstance(collection, SupportsHybrid)` — over
catching this, but it is the clear, typed fallback when an optional
operation is called on a backend that does not implement it.

### *exception* vd.base.UnsupportedFilterError

Bases: [`VdError`](_autosummary/vd.base.html.md#vd.base.VdError), [`ValueError`](https://docs.python.org/3/builtins/exceptions.html#ValueError)

Raised when a metadata filter uses an operator a backend cannot honor.

The canonical, backend-agnostic filter language lives in [`vd.filters`](_autosummary/vd.filters.html.md#module-vd.filters)
(a MongoDB-style JSON dialect). When a filter uses an operator outside a
backend’s documented subset — or one that does not exist at all — this is
raised, so the caller can simplify the filter or drop to the backend’s
native filter via the escape hatch (`collection.native`).

### *exception* vd.base.VdError

Bases: [`Exception`](https://docs.python.org/3/builtins/exceptions.html#Exception)

Base class for every error `vd` raises on its own behalf.


# _autosummary/vd.cli.html.md

# vd.cli

Command-line interface for vd.

Provides a CLI tool for common vd operations like listing backends,
exporting/importing collections, health checks, and more.

### Functions

| [`cmd_backends`](_autosummary/vd.cli.html.md#vd.cli.cmd_backends)(args)     | List available backends.                     |
|-------------------------------------------------------------------------|----------------------------------------------|
| [`cmd_benchmark`](_autosummary/vd.cli.html.md#vd.cli.cmd_benchmark)(args)    | Benchmark search performance.                |
| [`cmd_export`](_autosummary/vd.cli.html.md#vd.cli.cmd_export)(args)       | Export a collection.                         |
| [`cmd_health_check`](_autosummary/vd.cli.html.md#vd.cli.cmd_health_check)(args) | Check backend health.                        |
| [`cmd_import`](_autosummary/vd.cli.html.md#vd.cli.cmd_import)(args)       | Import into a collection.                    |
| [`cmd_install_info`](_autosummary/vd.cli.html.md#vd.cli.cmd_install_info)(args) | Get installation instructions for a backend. |
| [`cmd_migrate`](_autosummary/vd.cli.html.md#vd.cli.cmd_migrate)(args)      | Migrate a collection between backends.       |
| [`cmd_stats`](_autosummary/vd.cli.html.md#vd.cli.cmd_stats)(args)        | Show collection statistics.                  |
| [`cmd_validate`](_autosummary/vd.cli.html.md#vd.cli.cmd_validate)(args)     | Validate a collection.                       |
| [`main`](_autosummary/vd.cli.html.md#vd.cli.main)()                 | Main CLI entry point.                        |

### vd.cli.cmd_backends(args)

List available backends.

### vd.cli.cmd_benchmark(args)

Benchmark search performance.

### vd.cli.cmd_export(args)

Export a collection.

### vd.cli.cmd_health_check(args)

Check backend health.

### vd.cli.cmd_import(args)

Import into a collection.

### vd.cli.cmd_install_info(args)

Get installation instructions for a backend.

### vd.cli.cmd_migrate(args)

Migrate a collection between backends.

### vd.cli.cmd_stats(args)

Show collection statistics.

### vd.cli.cmd_validate(args)

Validate a collection.

### vd.cli.main()

Main CLI entry point.


# _autosummary/vd.config.html.md

# vd.config

Configuration management for vd.

Provides support for configuration files (YAML, TOML), environment variables,
and configuration profiles for managing backend connections.

### Functions

| [`apply_env_overrides`](_autosummary/vd.config.html.md#vd.config.apply_env_overrides)(config)               | Apply environment variable overrides to configuration.   |
|--------------------------------------------------------------------------------------------|----------------------------------------------------------|
| [`connect_from_config`](_autosummary/vd.config.html.md#vd.config.connect_from_config)([path, profile, ...]) | Connect to a backend using configuration from a file.    |
| [`create_example_config`](_autosummary/vd.config.html.md#vd.config.create_example_config)([format])           | Generate an example configuration file content.          |
| [`get_profile`](_autosummary/vd.config.html.md#vd.config.get_profile)(config[, profile])            | Get a specific profile from configuration.               |
| [`load_config`](_autosummary/vd.config.html.md#vd.config.load_config)([path, format])               | Load configuration from a file.                          |
| [`load_toml_config`](_autosummary/vd.config.html.md#vd.config.load_toml_config)(path)                    | Load configuration from a TOML file.                     |
| [`load_yaml_config`](_autosummary/vd.config.html.md#vd.config.load_yaml_config)(path)                    | Load configuration from a YAML file.                     |
| [`save_config`](_autosummary/vd.config.html.md#vd.config.save_config)(config, path, \*[, format])   | Save configuration to a file.                            |

### vd.config.apply_env_overrides(config)

Apply environment variable overrides to configuration.

Looks for environment variables with the `VD_` prefix:

- VD_BACKEND: Override backend name

* **Parameters:**
  **config** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Configuration dictionary
* **Returns:**
  Configuration with environment overrides applied
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> import os
>>> os.environ['VD_BACKEND'] = 'chroma'
>>> config = apply_env_overrides({'backend': 'memory'})
>>> config['backend']
'chroma'
```

### vd.config.connect_from_config(path=None, `*`, profile=None, apply_env=True, embedder=None, \*\*overrides)

Connect to a backend using configuration from a file.

* **Parameters:**
  * **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Path to configuration file. If not provided, searches for default
    config files.
  * **profile** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Profile name to use from configuration. Defaults to ‘default’ or
    the VD_PROFILE environment variable.
  * **apply_env** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to apply environment variable overrides
  * **embedder** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – Optional `text -> vector` convenience embedder, passed to
    [`vd.connect()`](_autosummary/vd.html.md#vd.connect). A vd config file describes the *backend
    connection*, not embedding — embedding stays the caller’s concern.
  * **\*\*overrides** – Additional keyword arguments to override configuration values
* **Returns:**
  Connected client instance
* **Return type:**
  [`Client`](_autosummary/vd.base.html.md#vd.base.Client)

### Examples

```pycon
>>> # With a config file
>>> client = connect_from_config('vd.yaml')
```

```pycon
>>> # With a specific profile
>>> client = connect_from_config('vd.yaml', profile='production')
```

```pycon
>>> # With environment variable VD_PROFILE=dev
>>> client = connect_from_config()
```

```pycon
>>> # With overrides
>>> client = connect_from_config('vd.yaml', persist_directory='./data')
```

### vd.config.create_example_config(format='yaml')

Generate an example configuration file content.

* **Parameters:**
  **format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Format of configuration: ‘yaml’ or ‘toml’
* **Returns:**
  Example configuration as a string
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> yaml_config = create_example_config('yaml')
>>> print(yaml_config)
>>> toml_config = create_example_config('toml')
```

### vd.config.get_profile(config, profile=None)

Get a specific profile from configuration.

* **Parameters:**
  * **config** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Full configuration dictionary
  * **profile** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Profile name. If not provided, uses ‘default’ or the profile
    specified by the VD_PROFILE environment variable.
* **Returns:**
  Profile configuration
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> config = {'profiles': {'dev': {'backend': 'memory'}, 'prod': {'backend': 'chroma'}}}
>>> dev_config = get_profile(config, 'dev')
>>> prod_config = get_profile(config, 'prod')
```

### vd.config.load_config(path=None, `*`, format=None)

Load configuration from a file.

Automatically detects format from file extension if not specified.

* **Parameters:**
  * **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Path to configuration file. If not provided, looks for default
    config files in: ./vd.yaml, ./vd.yml, ./vd.toml, ~/.vd/config.yaml, etc.
  * **format** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Configuration format: ‘yaml’ or ‘toml’. Auto-detected from extension
    if not provided.
* **Returns:**
  Configuration dictionary
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### Examples

```pycon
>>> config = load_config('vd.yaml')
>>> config = load_config('vd.toml')
>>> config = load_config()  # Looks for default config files
```

### vd.config.load_toml_config(path)

Load configuration from a TOML file.

* **Parameters:**
  **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to TOML configuration file
* **Returns:**
  Configuration dictionary
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
* **Raises:**
  * [**ImportError**](https://docs.python.org/3/builtins/exceptions.html#ImportError) – If tomli/tomllib is not available
  * [**FileNotFoundError**](https://docs.python.org/3/builtins/exceptions.html#FileNotFoundError) – If configuration file doesn’t exist

### vd.config.load_yaml_config(path)

Load configuration from a YAML file.

* **Parameters:**
  **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to YAML configuration file
* **Returns:**
  Configuration dictionary
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
* **Raises:**
  * [**ImportError**](https://docs.python.org/3/builtins/exceptions.html#ImportError) – If PyYAML is not installed
  * [**FileNotFoundError**](https://docs.python.org/3/builtins/exceptions.html#FileNotFoundError) – If configuration file doesn’t exist

### vd.config.save_config(config, path, `*`, format=None)

Save configuration to a file.

* **Parameters:**
  * **config** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Configuration dictionary to save
  * **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to save configuration file
  * **format** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Format to save: ‘yaml’ or ‘toml’. Auto-detected from extension
    if not provided.
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> config = {
...     'profiles': {
...         'dev': {'backend': 'memory'},
...         'prod': {'backend': 'chroma', 'persist_directory': './data'}
...     }
... }
>>> save_config(config, 'vd.yaml')
```


# _autosummary/vd.filters.html.md

# vd.filters

The canonical metadata-filter language for `vd`.

`vd` uses a single, backend-agnostic, MongoDB-style JSON dialect to filter
documents by metadata. This module is the **single source of truth** for that
language:

- [`SUPPORTED_FILTER_OPERATORS`](_autosummary/vd.filters.html.md#vd.filters.SUPPORTED_FILTER_OPERATORS) — every operator the language defines.
- [`matches_filter()`](_autosummary/vd.filters.html.md#vd.filters.matches_filter) — evaluate a filter against a metadata dict in Python.
  Used directly by backends that filter client-side (e.g. the `memory`
  backend), and the reference semantics every backend’s native translation
  must agree with.
- [`validate_filter()`](_autosummary/vd.filters.html.md#vd.filters.validate_filter) — walk a filter and fail loud
  ([`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError)) on any unknown / unsupported
  operator. Used by backends that translate the filter to a native query, so
  the caller gets a clear `vd` error instead of an opaque backend error.

## Filter syntax

A filter is a `dict`. Each key is either a **metadata field name** or a
**logical operator** (`$and`, `$or`, `$not`). A bare `{'field': value}`
is sugar for `{'field': {'$eq': value}}`. Multiple top-level fields combine
with an implicit `$and`.

Field operators (inside `{'field': {...}}`): `$eq`, `$ne`, `$gt`,
`$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$exists`, plus the string
operators `$startswith` (a prefix) and `$regex` (`re.search` on a string
value; a non-string value never matches). Backends that push filters down to a
native query declare which operators they translate: the string operators are not
among them unless stated, so those backends raise `UnsupportedFilterError`
rather than mistranslate (the in-memory matcher and client-side-filtering
backends support them).

Logical operators (top-level): `$and` / `$or` take a list of subfilters;
`$not` takes a single subfilter.

### Examples

```pycon
>>> matches_filter({'year': 2024, 'tag': 'ai'}, {'year': 2024})
True
>>> matches_filter({'year': 2024}, {'year': {'$gte': 2025}})
False
>>> matches_filter({'year': 2024}, {'$or': [{'year': 2024}, {'year': 2025}]})
True
>>> matches_filter({'tags': ['python', 'ai']}, {'tags': {'$in': ['ai']}})
True
>>> matches_filter({'a': 1}, {'b': {'$exists': False}})
True
>>> matches_filter({'a': 1}, {'$not': {'a': 1}})
False
```

An unknown operator fails loud rather than silently matching everything:

```pycon
>>> matches_filter({'a': 1}, {'a': {'$bogus': 1}})
Traceback (most recent call last):
    ...
vd.base.UnsupportedFilterError: Unknown filter operator '$bogus'. ...
```

### Module Attributes

| [`LOGICAL_OPERATORS`](_autosummary/vd.filters.html.md#vd.filters.LOGICAL_OPERATORS)          | Operators used at the top level of a filter to combine subfilters.   |
|-----------------------------------------------------------------------------|----------------------------------------------------------------------|
| [`FIELD_OPERATORS`](_autosummary/vd.filters.html.md#vd.filters.FIELD_OPERATORS)            | Operators used inside a `{'field': {...}}` condition.                |
| [`STRING_OPERATORS`](_autosummary/vd.filters.html.md#vd.filters.STRING_OPERATORS)           | The string operators of the language.                                |
| [`SUPPORTED_FILTER_OPERATORS`](_autosummary/vd.filters.html.md#vd.filters.SUPPORTED_FILTER_OPERATORS) | Every operator the canonical `vd` filter language defines.           |

### Functions

| [`matches_filter`](_autosummary/vd.filters.html.md#vd.filters.matches_filter)(metadata, filter)         | Return `True` if `metadata` satisfies the MongoDB-style `filter`.                                                                                                                     |
|-------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`validate_filter`](_autosummary/vd.filters.html.md#vd.filters.validate_filter)(filter, \*[, supported]) | Walk `filter` and raise [`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError) on any operator that is unknown or not in `supported`. |

### vd.filters.FIELD_OPERATORS *= frozenset({'$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$regex', '$startswith'})*

Operators used inside a `{'field': {...}}` condition.

### vd.filters.LOGICAL_OPERATORS *= frozenset({'$and', '$not', '$or'})*

Operators used at the top level of a filter to combine subfilters.

### vd.filters.STRING_OPERATORS *= frozenset({'$regex', '$startswith'})*

The string operators of the language. A backend that translates filters to a
native query and has not implemented these subtracts them from its supported set.

### vd.filters.SUPPORTED_FILTER_OPERATORS *= frozenset({'$and', '$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$not', '$or', '$regex', '$startswith'})*

Every operator the canonical `vd` filter language defines.

### vd.filters.matches_filter(metadata, filter)

Return `True` if `metadata` satisfies the MongoDB-style `filter`.

An empty or `None` filter matches everything. Unknown operators raise
[`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError) — they never silently match.

* **Parameters:**
  * **metadata** ([`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – A document’s metadata dict.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – A filter in the canonical `vd` dialect (see the module docstring).
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### Examples

```pycon
>>> matches_filter({'year': 2024}, None)
True
>>> matches_filter({'year': 2024, 'cat': 'tech'},
...                {'year': {'$gte': 2020}, 'cat': 'tech'})
True
>>> matches_filter({'views': 50}, {'views': {'$gte': 10, '$lte': 100}})
True
```

### vd.filters.validate_filter(filter, `*`, supported=frozenset({'$and', '$eq', '$exists', '$gt', '$gte', '$in', '$lt', '$lte', '$ne', '$nin', '$not', '$or', '$regex', '$startswith'}))

Walk `filter` and raise [`UnsupportedFilterError`](_autosummary/vd.base.html.md#vd.base.UnsupportedFilterError) on any
operator that is unknown or not in `supported`.

Backends that translate the canonical filter to a native query call this
with their own (possibly narrower) `supported` subset, so callers get a
clear `vd` error up front instead of an opaque backend error later.

* **Parameters:**
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – A filter in the canonical `vd` dialect. `None` / empty is valid.
  * **supported** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – The operator subset to allow. Defaults to every operator the language
    defines.
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> validate_filter({'year': {'$gte': 2020}})            # ok, returns None
>>> validate_filter({'a': {'$like': 'x%'}})                # not in the language
Traceback (most recent call last):
    ...
vd.base.UnsupportedFilterError: Unknown filter operator '$like'. ...
>>> validate_filter({'a': {'$exists': True}}, supported={'$eq'})
Traceback (most recent call last):
    ...
vd.base.UnsupportedFilterError: Filter operator '$exists' is not supported ...
```


# _autosummary/vd.health.html.md

# vd.health

Health check and validation utilities for vd.

Provides functions to check backend health, validate configurations,
and benchmark performance.

### Functions

| [`benchmark_insert`](_autosummary/vd.health.html.md#vd.health.benchmark_insert)(collection[, n_documents, ...])   | Benchmark document insertion performance.        |
|-----------------------------------------------------------------------------------------------------|--------------------------------------------------|
| [`benchmark_search`](_autosummary/vd.health.html.md#vd.health.benchmark_search)(collection, query, \*[, ...])     | Benchmark search performance on a collection.    |
| [`health_check_backend`](_autosummary/vd.health.html.md#vd.health.health_check_backend)(backend_name, \*\*config)     | Check if a backend is healthy and accessible.    |
| [`health_check_collection`](_autosummary/vd.health.html.md#vd.health.health_check_collection)(collection)                | Check collection health and compute basic stats. |

### vd.health.benchmark_insert(collection, n_documents=100, `*`, text_length=100, batch_size=10)

Benchmark document insertion performance.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to benchmark
  * **n_documents** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of documents to insert
  * **text_length** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Length of test documents
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for insertion
* **Returns:**
  Benchmark results
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> results = vd.benchmark_insert(docs, n_documents=50)
```

### vd.health.benchmark_search(collection, query, `*`, n_queries=100, limit=10)

Benchmark search performance on a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to benchmark
  * **query** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Query text to use
  * **n_queries** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of queries to run
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of results per query
* **Returns:**
  Benchmark results with:
  - total_time: Total time for all queries
  - avg_latency: Average query latency
  - min_latency: Minimum latency
  - max_latency: Maximum latency
  - p50, p95, p99: Latency percentiles
  - queries_per_second: Throughput
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> # Add some documents...
>>> results = vd.benchmark_search(docs, "test query", n_queries=50)
```

### vd.health.health_check_backend(backend_name, \*\*config)

Check if a backend is healthy and accessible.

* **Parameters:**
  * **backend_name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Backend name to check
  * **\*\*config** – Backend-specific configuration
* **Returns:**
  Health report with keys:
  - status: ‘healthy’, ‘unhealthy’, or ‘unavailable’
  - available: Whether backend is installed
  - registered: Whether backend is registered
  - message: Status message
  - details: Additional details (if connected successfully)
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> status = vd.health_check_backend('memory')
>>> print(status['status'])
'healthy'
```

### vd.health.health_check_collection(collection)

Check collection health and compute basic stats.

* **Parameters:**
  **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to check
* **Returns:**
  Health report
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> status = vd.health_check_collection(docs)
```


# _autosummary/vd.io.html.md

# vd.io

Import/export utilities for vd collections.

This module provides functions to export collections to various formats
and import data from different sources.

### Functions

| [`export_collection`](_autosummary/vd.io.html.md#vd.io.export_collection)(collection, output_path, \*)     | Export a collection to a file in the specified format.            |
|-----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------|
| [`export_to_directory`](_autosummary/vd.io.html.md#vd.io.export_to_directory)(collection, output_dir, \*)    | Export collection as a directory with one JSON file per document. |
| [`export_to_json`](_autosummary/vd.io.html.md#vd.io.export_to_json)(collection, output_path, \*[, ...]) | Export a collection to JSON format.                               |
| [`export_to_jsonl`](_autosummary/vd.io.html.md#vd.io.export_to_jsonl)(collection, output_path, \*)       | Export a collection to JSONL (JSON Lines) format.                 |
| [`import_collection`](_autosummary/vd.io.html.md#vd.io.import_collection)(collection, input_path, \*)      | Import documents into a collection from a file.                   |
| [`import_from_directory`](_autosummary/vd.io.html.md#vd.io.import_from_directory)(collection, input_dir, \*)   | Import documents from a directory of JSON files.                  |
| [`import_from_json`](_autosummary/vd.io.html.md#vd.io.import_from_json)(collection, input_path, \*)       | Import documents from JSON format into a collection.              |
| [`import_from_jsonl`](_autosummary/vd.io.html.md#vd.io.import_from_jsonl)(collection, input_path, \*)      | Import documents from JSONL format into a collection.             |

### vd.io.export_collection(collection, output_path, `*`, format='jsonl', \*\*kwargs)

Export a collection to a file in the specified format.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to export
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output file/directory path
  * **format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Export format: ‘jsonl’, ‘json’, ‘directory’
  * **\*\*kwargs** – Additional format-specific options
* **Returns:**
  Number of documents exported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> vd.export_collection(docs, 'backup.jsonl')
```

### vd.io.export_to_directory(collection, output_dir, `*`, include_vectors=True)

Export collection as a directory with one JSON file per document.

Useful for version control and easy browsing.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to export
  * **output_dir** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output directory path
  * **include_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to include vectors
* **Returns:**
  Number of documents exported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.io.export_to_json(collection, output_path, `*`, include_vectors=True, indent=2)

Export a collection to JSON format.

Creates a JSON array of all documents.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to export
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output file path
  * **include_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to include embedding vectors
  * **indent** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – JSON indentation (None for compact)
* **Returns:**
  Number of documents exported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.io.export_to_jsonl(collection, output_path, `*`, include_vectors=True)

Export a collection to JSONL (JSON Lines) format.

Each line is a JSON object representing a document.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to export
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Output file path
  * **include_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to include embedding vectors in the export
* **Returns:**
  Number of documents exported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> docs['doc1'] = "Hello"
>>> vd.export_to_jsonl(docs, 'backup.jsonl')
1
```

### vd.io.import_collection(collection, input_path, `*`, format=None, \*\*kwargs)

Import documents into a collection from a file.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to import into
  * **input_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input file/directory path
  * **format** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Import format: ‘jsonl’, ‘json’, ‘directory’
    If None, inferred from file extension
  * **\*\*kwargs** – Additional format-specific options
* **Returns:**
  Number of documents imported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> vd.import_collection(docs, 'backup.jsonl')
```

### vd.io.import_from_directory(collection, input_dir, `*`, batch_size=100, skip_existing=False, pattern='\*.json')

Import documents from a directory of JSON files.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to import into
  * **input_dir** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input directory path
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for adding documents
  * **skip_existing** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, skip documents with IDs that already exist
  * **pattern** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – File pattern to match
* **Returns:**
  Number of documents imported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.io.import_from_json(collection, input_path, `*`, batch_size=100, skip_existing=False)

Import documents from JSON format into a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to import into
  * **input_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input file path
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for adding documents
  * **skip_existing** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, skip documents with IDs that already exist
* **Returns:**
  Number of documents imported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.io.import_from_jsonl(collection, input_path, `*`, batch_size=100, skip_existing=False)

Import documents from JSONL format into a collection.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to import into
  * **input_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Input file path
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for adding documents
  * **skip_existing** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, skip documents with IDs that already exist
* **Returns:**
  Number of documents imported
* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> vd.import_from_jsonl(docs, 'backup.jsonl')
1
```


# _autosummary/vd.migration.html.md

# vd.migration

Migration utilities for moving data between backends.

Provides functions to migrate collections between different vector database
backends while preserving all data, metadata, and embeddings.

### Functions

| [`copy_collection`](_autosummary/vd.migration.html.md#vd.migration.copy_collection)(source, target, \*[, ...])        | Copy a collection with flexible source/target specification.      |
|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------|
| [`migrate_client`](_autosummary/vd.migration.html.md#vd.migration.migrate_client)(source_client, target_client, \*)  | Migrate all (or selected) collections from one client to another. |
| [`migrate_collection`](_autosummary/vd.migration.html.md#vd.migration.migrate_collection)(source_collection, ...[, ...]) | Migrate a collection from one backend to another.                 |

### vd.migration.copy_collection(source, target, `*`, batch_size=100, preserve_vectors=True)

Copy a collection with flexible source/target specification.

* **Parameters:**
  * **source** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)] | [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Either a Collection object or (backend_name, collection_name) tuple
  * **target** ([`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)] | [`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Either a Collection object or (backend_name, collection_name, config) tuple
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for copying
  * **preserve_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to preserve vectors
* **Returns:**
  Migration statistics
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> # Copy between backends
>>> stats = vd.copy_collection(
...     source=('memory', 'docs'),
...     target=('chroma', 'docs', {'persist_directory': './data'}),
... )
```

### vd.migration.migrate_client(source_client, target_client, `*`, collection_names=None, batch_size=100, preserve_vectors=True, progress_callback=None)

Migrate all (or selected) collections from one client to another.

* **Parameters:**
  * **source_client** ([`Client`](_autosummary/vd.base.html.md#vd.base.Client)) – Source database client
  * **target_client** ([`Client`](_autosummary/vd.base.html.md#vd.base.Client)) – Target database client
  * **collection_names** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Specific collections to migrate. If None, migrates all.
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Batch size for migration
  * **preserve_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to preserve vectors
  * **progress_callback** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`None`](https://docs.python.org/3/builtins/constants.html#None)]]) – Function called with (collection_name, current, total)
* **Returns:**
  Overall migration statistics
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> source = vd.connect('memory')
>>> target = vd.connect('chroma', persist_directory='./backup')
>>> stats = vd.migrate_client(source, target)
```

### vd.migration.migrate_collection(source_collection, target_collection, `*`, batch_size=100, preserve_vectors=True, progress_callback=None, skip_existing=False)

Migrate a collection from one backend to another.

* **Parameters:**
  * **source_collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Source collection to migrate from
  * **target_collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Target collection to migrate to
  * **batch_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of documents to migrate per batch
  * **preserve_vectors** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to preserve pre-computed vectors
  * **progress_callback** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`None`](https://docs.python.org/3/builtins/constants.html#None)]]) – Function called with (current, total) to report progress
  * **skip_existing** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, skip documents that already exist in target
* **Returns:**
  Migration statistics with keys:
  - total: Total documents in source
  - migrated: Number of documents migrated
  - skipped: Number of documents skipped
  - failed: Number of failures
  - errors: List of error messages
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> import vd
>>> # Create source and target
>>> source_client = vd.connect('memory')
>>> target_client = vd.connect('chroma', persist_directory='./data')
>>> source = source_client.get_collection('my_docs')
>>> target = target_client.create_collection('my_docs')
>>>
>>> # Migrate
>>> stats = vd.migrate_collection(source, target)
>>> print(f"Migrated {stats['migrated']} documents")
```


# _autosummary/vd.requirements.html.md

# vd.requirements

Setup assistance: turning provider metadata into actionable diagnostics.

Choosing a vector database ([`vd.providers`](_autosummary/vd.html.md#vd.providers)) is half the job; *getting it
running* is the other half, and the effort is dominated by the deployment
archetype, not the algorithm. This module implements the report’s §10
`check_requirements` scope:

- **embedded** backends — is the pip package importable? platform/version
  quirks (Milvus Lite is not native-Windows; sqlite-vec needs SQLite >= 3.41)?
- **server** backends — is the client installed, and is something answering on
  the expected port?
- **managed** backends — is the client installed, and are the required
  environment variables set?

Every check ends with the single highest-leverage output: the *next step* —
the exact command or action that moves the user forward.

### Functions

| [`check_requirements`](_autosummary/vd.requirements.html.md#vd.requirements.check_requirements)(backend, \*[, verbose])   | Diagnose whether `backend` is ready to use, and say what to do if not.   |
|-----------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|
| [`install_backend`](_autosummary/vd.requirements.html.md#vd.requirements.install_backend)(backend, \*[, run])          | Return (and optionally run) the `pip install` command for `backend`.     |
| [`setup_guide`](_autosummary/vd.requirements.html.md#vd.requirements.setup_guide)(backend)                         | Return a full, copy-pasteable setup playbook for `backend`.              |

### vd.requirements.check_requirements(backend, `*`, verbose=True)

Diagnose whether `backend` is ready to use, and say what to do if not.

Runs an installed-check plus archetype-specific checks (embedded / server /
managed), then computes the single most useful *next step*.

* **Parameters:**
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – A provider name (see [`vd.list_all_backends()`](_autosummary/vd.html.md#vd.list_all_backends)).
  * **verbose** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Print a human-readable report (in addition to returning the dict).
* **Returns:**
  `{"backend", "archetype", "ok", "checks", "next_step"}` where
  `checks` is a list of `{"name", "ok", "detail"}` records.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> report = check_requirements('memory', verbose=False)
>>> report['ok']
True
```

### vd.requirements.install_backend(backend, `*`, run=False)

Return (and optionally run) the `pip install` command for `backend`.

* **Parameters:**
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Provider name.
  * **run** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If `True`, actually invoke pip in the current interpreter. If
    `False` (the default), only return the command — the caller decides.
* **Returns:**
  The pip command (or a note that nothing is needed).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.requirements.setup_guide(backend)

Return a full, copy-pasteable setup playbook for `backend`.

Covers: the pip install, a Docker one-liner for server backends, the
environment variables for managed backends, a verify command, and the
relevant documentation links.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/vd.search.html.md

# vd.search

Advanced search utilities for vd.

Provides functions for multi-query search, search result merging, and
other advanced search patterns.

### Module Attributes

| [`BM25_ENGINES`](_autosummary/vd.search.html.md#vd.search.BM25_ENGINES)   | name -> `(corpus_tokens, *, k1, b) -> scorer`.   |
|-----------------------------------------------------------------|--------------------------------------------------|

### Functions

| [`bm25_lexical_search`](_autosummary/vd.search.html.md#vd.search.bm25_lexical_search)(collection, query_text, \*)    | Brute-force BM25 lexical search over a vd collection's stored `text`.   |
|-----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`deduplicate_results`](_autosummary/vd.search.html.md#vd.search.deduplicate_results)(results, \*[, key, keep])      | Remove duplicate results.                                               |
| [`hybrid_search`](_autosummary/vd.search.html.md#vd.search.hybrid_search)(collection, query, \*[, ...])        | Hybrid (dense + lexical) search that works on any vd Collection.        |
| [`multi_query_search`](_autosummary/vd.search.html.md#vd.search.multi_query_search)(collection, queries, \*[, ...]) | Search with multiple queries and combine results.                       |
| [`reciprocal_rank_fusion`](_autosummary/vd.search.html.md#vd.search.reciprocal_rank_fusion)(result_lists, \*[, k])      | Combine multiple result lists using Reciprocal Rank Fusion.             |
| [`search_similar_to_document`](_autosummary/vd.search.html.md#vd.search.search_similar_to_document)(collection, doc_id, \*) | Find documents similar to a specific document.                          |
| [`search_with_feedback`](_autosummary/vd.search.html.md#vd.search.search_with_feedback)(collection, query, \*[, ...]) | Search with relevance feedback (Rocchio algorithm).                     |

### Classes

| [`BM25Index`](_autosummary/vd.search.html.md#vd.search.BM25Index)(collection, \*[, filter, tokenize, ...])   | A reusable Okapi BM25 index over a vd collection's stored `text`.       |
|-------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`Bm25sEngine`](_autosummary/vd.search.html.md#vd.search.Bm25sEngine)(corpus_tokens, \*, k1, b)                | A BM25 scorer backed by [bm25s](https://github.com/xhluca/bm25s) (MIT). |

### *class* vd.search.BM25Index(collection, \*, filter=None, tokenize=<function \_tokenize>, k1=1.5, b=0.75, engine='python')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A reusable Okapi BM25 index over a vd collection’s stored `text`.

Builds the **query-independent** term statistics — postings lists
(`term -> [(doc, tf)]`), document lengths, and the mean length — once
in `__init__()`, then answers many queries against them via
[`search()`](_autosummary/vd.search.html.md#vd.search.BM25Index.search). This is the build-once / query-many companion to
[`bm25_lexical_search()`](_autosummary/vd.search.html.md#vd.search.bm25_lexical_search) (which builds a throwaway index for a single
query): for batch evaluation or any repeated querying of the same
collection it turns an O(N · Q) workload (re-tokenizing every document on
every query) into O(N + scoring · Q).

Construction is **O(N)** in the collection size; each [`search()`](_autosummary/vd.search.html.md#vd.search.BM25Index.search) is
O(matching documents). Fine for prototypes and collections up to ~100k
documents; for larger workloads switch to a backend with a native text
index (weaviate, elasticsearch, redis, lancedb, …).

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Any vd Collection (or mapping-like `id -> obj` exposing `.text` and
    `.metadata`). Documents whose `text` is empty contribute zero score
    and are dropped at build time.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Canonical `vd` metadata filter, applied **once** at build time (via
    [`vd.filters.matches_filter()`](_autosummary/vd.filters.html.md#vd.filters.matches_filter)) so the index covers only the
    matching documents and its statistics reflect that subset.
  * **tokenize** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Tokenizer (default: lowercased `\w+` tokens). Pass a custom one for
    stemming, CJK, etc.
  * **k1** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – The Okapi hyperparameters [`search()`](_autosummary/vd.search.html.md#vd.search.BM25Index.search) uses when it is given none.
  * **b** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – The Okapi hyperparameters [`search()`](_autosummary/vd.search.html.md#vd.search.BM25Index.search) uses when it is given none.
  * **engine** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – 

    `"python"` (default): the pure-Python postings index, no dependency,
    `k1`/`b` free at query time. `"bm25s"`: the scores are computed
    once at build time by [bm25s](https://github.com/xhluca/bm25s) (MIT;
    `pip install vd[bm25s]`), which answers a query with common words
    tens to hundreds of times faster past ~10k documents. Same scores (to
    float32 rounding) and the same ranking, up to the order of scores that
    are equal to that rounding. Other `k1`/`b` at query time cost one
    more build each. See [`BM25_ENGINES`](_autosummary/vd.search.html.md#vd.search.BM25_ENGINES).

### Examples

```pycon
>>> import vd
>>> c = vd.connect('memory').create_collection('t', dimension=2)
>>> c['a'] = vd.Document(id='a', text='the quick brown fox', vector=[1.0, 0.0])
>>> c['b'] = vd.Document(id='b', text='lazy dog sleeps', vector=[0.0, 1.0])
>>> index = vd.BM25Index(c)
>>> index.search('quick fox', limit=1)[0]['id']
'a'
```

#### search(query_text, `*`, limit=10, k1=None, b=None)

Okapi BM25 scores for `query_text` over the indexed documents.

Returns result dicts in the same shape as `Collection.search()` —
`{"id", "text", "score", "metadata"}` — sorted by descending score,
ties in document order. `k1` / `b` are the standard Okapi
hyperparameters, defaulting to the index’s; every engine accepts other
values per query (the `"bm25s"` engine builds one more index for each
new pair, so its fast path is the build-time pair).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### vd.search.BM25_ENGINES *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)* *= {'bm25s': <class 'vd.search.Bm25sEngine'>, 'python': None}*

name -> `(corpus_tokens, *,
k1, b) -> scorer`. `"python"` is the built-in postings index itself.

* **Type:**
  The scoring engines [`BM25Index`](_autosummary/vd.search.html.md#vd.search.BM25Index) can build

### *class* vd.search.Bm25sEngine(corpus_tokens, `*`, k1, b)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A BM25 scorer backed by [bm25s](https://github.com/xhluca/bm25s) (MIT).

Called as `engine(query_tokens, limit=..., k1=..., b=...) -> [(doc_idx, score)]`.
bm25s computes every score at index time for one `(k1, b)`; this engine keeps the
corpus tokens and builds an index per `(k1, b)` on first use (the build-time
pair is pinned; of the others the [`max_indexes`](_autosummary/vd.search.html.md#vd.search.Bm25sEngine.max_indexes) most recently used are
kept), so callers can still vary them per query, as with
the pure-Python engine, at the cost of one build per new pair.

bm25s’s Lucene variant drops the constant `(k1 + 1)` from the numerator, so its
scores are multiplied back by it: the result is vd’s own Okapi score (to float32
rounding), which matters to callers that calibrate on score values. Ties are put
back in document order, and a repeated query term counts once, as in the
pure-Python engine. Picklable.

#### max_indexes *= 4*

How many `(k1, b)` indexes to keep built, the pinned build-time pair included.

### vd.search.bm25_lexical_search(collection, query_text, `*`, limit=10, filter=None, k1=1.5, b=0.75)

Brute-force BM25 lexical search over a vd collection’s stored `text`.

Builds a throwaway [`BM25Index`](_autosummary/vd.search.html.md#vd.search.BM25Index) over `collection` and runs a single
query against it. Used as the default lexical side of [`hybrid_search()`](_autosummary/vd.search.html.md#vd.search.hybrid_search)
when a collection does not implement `SupportsHybrid`.

Cost is **O(N)** in the collection size — fine for prototypes and
collections up to ~100k documents. **For repeated queries over the same
collection, build a** [`BM25Index`](_autosummary/vd.search.html.md#vd.search.BM25Index) **once and call**
[`BM25Index.search()`](_autosummary/vd.search.html.md#vd.search.BM25Index.search) **per query** instead of calling this function in a
loop — the term statistics are then computed once rather than on every call.
For larger workloads, switch to a backend with native hybrid search
(weaviate, elasticsearch, redis, lancedb, …) or pass a custom `lexical_search`
callable to [`hybrid_search()`](_autosummary/vd.search.html.md#vd.search.hybrid_search) that consults a real text index.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Any vd Collection. Documents whose `text` is empty contribute zero
    score and are filtered out of the result.
  * **query_text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The lexical query.
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Maximum number of results.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Canonical `vd` metadata filter. Applied client-side via
    [`vd.filters.matches_filter()`](_autosummary/vd.filters.html.md#vd.filters.matches_filter).
  * **k1** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – BM25 hyperparameters. Defaults match the standard Okapi BM25.
  * **b** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – BM25 hyperparameters. Defaults match the standard Okapi BM25.
* **Returns:**
  Result dicts in the same shape as `Collection.search()` —
  `{"id", "text", "score", "metadata"}` — sorted by descending score.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> c = vd.connect('memory').create_collection('t', dimension=2)
>>> c['a'] = vd.Document(id='a', text='the quick brown fox', vector=[1.0, 0.0])
>>> c['b'] = vd.Document(id='b', text='lazy dog sleeps', vector=[0.0, 1.0])
>>> hits = bm25_lexical_search(c, 'quick fox', limit=1)
>>> hits[0]['id']
'a'
```

### vd.search.deduplicate_results(results, `*`, key='id', keep='first')

Remove duplicate results.

* **Parameters:**
  * **results** ([`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Search results
  * **key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Field to check for duplicates
  * **keep** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Which duplicate to keep: ‘first’ or ‘highest_score’
* **Yields:**
  *dict* – Deduplicated results
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> results = [
...     {'id': 'doc1', 'score': 0.9},
...     {'id': 'doc1', 'score': 0.8},
...     {'id': 'doc2', 'score': 0.7}
... ]
>>> unique = list(deduplicate_results(iter(results)))
>>> len(unique)
2
```

### vd.search.hybrid_search(collection, query, `*`, query_text=None, limit=10, filter=None, k_dense=None, k_lexical=None, rrf_k=60, lexical_search=None, egress=None, \*\*kwargs)

Hybrid (dense + lexical) search that works on any vd Collection.

Dispatches to the collection’s native `hybrid_search` when it implements
[`SupportsHybrid`](_autosummary/vd.html.md#vd.SupportsHybrid) (efficient, server-side). Otherwise fuses the
collection’s own dense [`search()`](_autosummary/vd.html.md#vd.Collection.search) with a client-side
lexical scan (default: [`bm25_lexical_search()`](_autosummary/vd.search.html.md#vd.search.bm25_lexical_search)) via **Reciprocal Rank
Fusion**.

The portable contract is RRF. Backend-specific knobs (weighted blend
`alpha`, fusion-type variants, native ranker choices) are accepted via
`**kwargs` and forwarded to the adapter when it has a native
implementation; they are ignored by the client-side fallback.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Any vd Collection — native-hybrid or not.
  * **query** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]) – Query text (embedded by the collection if it has an embedder) or a
    pre-computed query vector. When `query` is a vector, `query_text`
    is **required**.
  * **query_text** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Explicit text for the lexical side. Defaults to `query` when
    `query` is a string.
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of fused results to return.
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Canonical `vd` metadata filter, applied to both sub-searches.
  * **k_dense** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – How many results to fetch from each sub-search before fusion. Default
    is `max(4 * limit, 50)` for each side. Widen for higher recall.
  * **k_lexical** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – How many results to fetch from each sub-search before fusion. Default
    is `max(4 * limit, 50)` for each side. Widen for higher recall.
  * **rrf_k** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Reciprocal Rank Fusion constant (typically 60).
  * **lexical_search** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]]]) – Custom `lexical_search(collection, query_text, *, limit, filter,
    \*\*kwargs) -> list[SearchResult]`. Defaults to
    [`bm25_lexical_search()`](_autosummary/vd.search.html.md#vd.search.bm25_lexical_search). Used only on the fallback path; on the
    native path it is ignored with a `UserWarning`.
  * **egress** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]) – Per-result transform applied before yielding.
  * **\*\*kwargs** – Extra options. On the native path they are forwarded to the adapter
    (e.g. `alpha=0.7` on weaviate). On the fallback path they are
    ignored.
* **Yields:**
  *dict* – Fused result dicts. `score` is the RRF score on the fallback path,
  or the adapter’s fused score on the native path.
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> col = client.create_collection('docs', dimension=2)
>>> col['a'] = vd.Document(id='a', text='cats purr',
...                        vector=[1.0, 0.0])
>>> col['b'] = vd.Document(id='b', text='dogs bark',
...                        vector=[0.0, 1.0])
>>> hits = list(vd.hybrid_search(col, [0.9, 0.1], query_text='cats',
...                              limit=1))
>>> hits[0]['id']
'a'
```

### vd.search.multi_query_search(collection, queries, `*`, limit=10, combine='interleave', filter=None, \*\*kwargs)

Search with multiple queries and combine results.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to search
  * **queries** ([`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Multiple query strings
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Total number of results to return
  * **combine** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – 

    How to combine results:
    - ’interleave’: Interleave results from each query
    - ’concatenate’: Concatenate all results
    - ’union’: Remove duplicates across queries
    - ’best’: Take best results across all queries
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Metadata filter
  * **\*\*kwargs** – Additional search options
* **Yields:**
  *dict* – Search results
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> results = vd.multi_query_search(
...     docs,
...     ["What is AI?", "How does ML work?"],
...     limit=10
... )
```

### vd.search.reciprocal_rank_fusion(result_lists, `*`, k=60)

Combine multiple result lists using Reciprocal Rank Fusion.

RRF is a simple yet effective way to combine rankings from multiple sources.

* **Parameters:**
  * **result_lists** ([`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]]) – Multiple lists of search results
  * **k** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Constant for RRF formula (typically 60)
* **Returns:**
  Combined and re-ranked results
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> results1 = [{'id': 'doc1', 'score': 0.9}, {'id': 'doc2', 'score': 0.8}]
>>> results2 = [{'id': 'doc2', 'score': 0.95}, {'id': 'doc3', 'score': 0.7}]
>>> combined = reciprocal_rank_fusion([results1, results2])
```

### vd.search.search_similar_to_document(collection, doc_id, `*`, limit=10, exclude_self=True, filter=None, \*\*kwargs)

Find documents similar to a specific document.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to search
  * **doc_id** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – ID of the reference document
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of similar documents to return
  * **exclude_self** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to exclude the reference document from results
  * **filter** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]) – Metadata filter
  * **\*\*kwargs** – Additional search options
* **Yields:**
  *dict* – Search results
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> similar = vd.search_similar_to_document(docs, 'doc1', limit=5)
```

### vd.search.search_with_feedback(collection, query, `*`, relevant_ids=None, irrelevant_ids=None, alpha=1.0, beta=0.75, gamma=0.15, limit=10, \*\*kwargs)

Search with relevance feedback (Rocchio algorithm).

Adjusts the query based on relevant and irrelevant documents.

* **Parameters:**
  * **collection** ([`Collection`](_autosummary/vd.base.html.md#vd.base.Collection)) – Collection to search
  * **query** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Original query
  * **relevant_ids** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – IDs of relevant documents
  * **irrelevant_ids** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – IDs of irrelevant documents
  * **alpha** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Weight for original query
  * **beta** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Weight for relevant documents
  * **gamma** ([`float`](https://docs.python.org/3/builtins/functions.html#float)) – Weight for irrelevant documents (negative)
  * **limit** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of results
  * **\*\*kwargs** – Additional search options
* **Yields:**
  *dict* – Search results
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*Any*](https://docs.python.org/3/library/typing.html#typing.Any)]]

### Examples

```pycon
>>> import vd
>>> client = vd.connect('memory')
>>> docs = client.create_collection('test')
>>> results = vd.search_with_feedback(
...     docs,
...     "machine learning",
...     relevant_ids=['doc1', 'doc2'],
...     irrelevant_ids=['doc5']
... )
```


# _autosummary/vd.text.html.md

# vd.text

Text preprocessing and chunking utilities for vd.

Provides functions to clean, normalize, and chunk text before adding to
vector databases.

### Functions

| [`chunk_documents`](_autosummary/vd.text.html.md#vd.text.chunk_documents)(documents[, chunk_size, ...])    | Chunk multiple documents while preserving metadata.   |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------------|
| [`chunk_text`](_autosummary/vd.text.html.md#vd.text.chunk_text)(text[, chunk_size, overlap, ...])     | Chunk text into smaller pieces.                       |
| [`clean_text`](_autosummary/vd.text.html.md#vd.text.clean_text)(text, \*[, lowercase, ...])           | Clean and normalize text.                             |
| [`extract_metadata`](_autosummary/vd.text.html.md#vd.text.extract_metadata)(text, \*[, extract_title, ...]) | Extract metadata from text.                           |
| [`normalize_whitespace`](_autosummary/vd.text.html.md#vd.text.normalize_whitespace)(text)                       | Normalize whitespace in text.                         |
| [`truncate_text`](_autosummary/vd.text.html.md#vd.text.truncate_text)(text, max_length, \*[, suffix])    | Truncate text to maximum length.                      |

### vd.text.chunk_documents(documents, chunk_size=500, `*`, overlap=50, strategy='chars', id_template='{doc_id}_chunk_{chunk_num}', preserve_metadata=True)

Chunk multiple documents while preserving metadata.

* **Parameters:**
  * **documents** ([`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]) – Iterator of (doc_id, text) or (doc_id, text, metadata) tuples
  * **chunk_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Size of each chunk
  * **overlap** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Overlap between chunks
  * **strategy** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Chunking strategy (see chunk_text)
  * **id_template** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Template for chunk IDs. Can use {doc_id} and {chunk_num}
  * **preserve_metadata** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to copy metadata to all chunks
* **Yields:**
  *tuple* – (chunk_id, chunk_text, metadata) tuples
* **Return type:**
  [*Iterator*](https://docs.python.org/3/library/typing.html#typing.Iterator)[[*tuple*](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*str*](https://docs.python.org/3/builtins/stdtypes.html#str), [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)]]

### Examples

```pycon
>>> docs = [('doc1', 'Long text...', {'author': 'Alice'})]
>>> chunks = list(chunk_documents(docs, chunk_size=20))
>>> len(chunks) >= 1
True
```

### vd.text.chunk_text(text, chunk_size=500, `*`, overlap=50, strategy='chars', preserve_sentences=True)

Chunk text into smaller pieces.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to chunk
  * **chunk_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Target size of each chunk (in characters or tokens depending on strategy)
  * **overlap** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of characters/tokens to overlap between chunks. Must be smaller than
    `chunk_size` where chunks are cut by size (words, or chars without
    `preserve_sentences`)
  * **strategy** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – 

    Chunking strategy:
    - ’chars’: Character-based chunking
    - ’words’: Word-based chunking
    - ’sentences’: Sentence-based chunking
    - ’paragraphs’: Paragraph-based chunking
  * **preserve_sentences** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Try to avoid breaking sentences when using chars/words strategy
* **Returns:**
  List of text chunks
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### Examples

```pycon
>>> text = "This is sentence one. This is sentence two. This is sentence three."
>>> chunks = chunk_text(text, chunk_size=30, strategy='chars')
>>> len(chunks) >= 2
True
```

```pycon
>>> chunks = chunk_text(text, strategy='sentences')
>>> len(chunks)
3
```

### vd.text.clean_text(text, `*`, lowercase=False, remove_extra_whitespace=True, remove_urls=False, remove_emails=False, remove_numbers=False, remove_punctuation=False)

Clean and normalize text.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to clean
  * **lowercase** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Convert to lowercase
  * **remove_extra_whitespace** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Collapse multiple spaces/newlines
  * **remove_urls** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Remove URLs
  * **remove_emails** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Remove email addresses
  * **remove_numbers** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Remove numbers
  * **remove_punctuation** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Remove punctuation
* **Returns:**
  Cleaned text
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> text = "Hello   World!  Visit https://example.com"
>>> clean_text(text, remove_urls=True)
'Hello World! Visit'
>>> clean_text(text, lowercase=True, remove_punctuation=True)
'hello world visit httpsexamplecom'
```

### vd.text.extract_metadata(text, `*`, extract_title=True, extract_length=True, extract_word_count=True, extract_language=False)

Extract metadata from text.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to analyze
  * **extract_title** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Extract first line as title
  * **extract_length** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Add text length
  * **extract_word_count** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Add word count
  * **extract_language** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Detect language (requires langdetect)
* **Returns:**
  Extracted metadata
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]

### Examples

```pycon
>>> text = "My Title\n\nThis is the content."
>>> meta = extract_metadata(text)
>>> meta['title']
'My Title'
>>> meta['char_count']
30
```

### vd.text.normalize_whitespace(text)

Normalize whitespace in text.

Replaces tabs, multiple spaces, and multiple newlines with single versions.

* **Parameters:**
  **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to normalize
* **Returns:**
  Normalized text
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> normalize_whitespace("Hello\t\tWorld  \n\n\nTest")
'Hello World \nTest'
```

### vd.text.truncate_text(text, max_length, `*`, suffix='...')

Truncate text to maximum length.

* **Parameters:**
  * **text** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to truncate
  * **max_length** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Maximum length
  * **suffix** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Suffix to add to truncated text
* **Returns:**
  Truncated text
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> truncate_text("This is a long text", 10)
'This is...'
```


# _autosummary/vd.time_indexed.html.md

# vd.time_indexed

Time-indexed vector collection wrapper.

Wraps any vd `Collection` and adds an in-memory sorted `(timestamp, id)`
index, enabling efficient retrieval by time window, fixed-window aggregation
(daily/hourly buckets), and time-bounded semantic search.

The wrapper is backend-agnostic: it works with any object that satisfies the
vd `Collection` protocol (`MutableMapping` + `search`). A timestamp is
stored in the document’s metadata twice: as an ISO-8601 string in UTC, to read,
and as a number (seconds since 1970, under `"<ts_field>_epoch"`), to filter on:
several databases (Qdrant, Chroma, Pinecone) compare numbers only.

### Examples

```pycon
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
```

### Functions

| [`count_docs`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.count_docs)(docs)     | `len` reducer that also handles generator inputs.                  |
|-----------------------------------------------------------------------|--------------------------------------------------------------------|
| [`mean_vector`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.mean_vector)(docs)    | Element-wise mean of document embeddings.                          |
| [`parse_window`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.parse_window)(window) | Parse a window spec into a `timedelta`.                            |
| [`to_datetime`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.to_datetime)(ts)      | Coerce a timestamp-like value into a tz-aware UTC `datetime`.      |
| [`to_iso`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.to_iso)(ts)           | ISO-8601 (UTC) string suitable for cross-backend metadata storage. |

### Classes

| [`TimeIndexedCollection`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.TimeIndexedCollection)(collection, \*[, ...])   | Time-indexed wrapper over any vd `Collection`.   |
|-------------------------------------------------------------------------------------------------|--------------------------------------------------|
| [`WindowSlice`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.WindowSlice)(start, end)                        | A time window: `[start, end)`.                   |

### *class* vd.time_indexed.TimeIndexedCollection(collection, \*, ts_field='ts', ts_parser=<function to_datetime>, epoch_field=None)

Bases: [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

Time-indexed wrapper over any vd `Collection`.

Maintains a sorted `(ts_epoch, id)` index alongside the underlying
collection. Each stored document MUST carry a timestamp in its metadata
under `ts_field` (default `"ts"`). The stored value is normalized to
an ISO-8601 string in UTC, and stored as a number too, under
`epoch_field`: that is what [`search_window()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.TimeIndexedCollection.search_window) filters on.

* **Parameters:**
  * **collection** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)) – Any vd Collection (MutableMapping + `search`).
  * **ts_field** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Metadata key holding the timestamp.
  * **ts_parser** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)]) – Optional custom parser `Any -> datetime`. Defaults to
    [`to_datetime()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.to_datetime). A naive datetime counts as UTC.
  * **epoch_field** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Metadata key for the time as a number (seconds since 1970). Defaults to
    `"<ts_field>_epoch"`. The wrapper owns it: it overwrites what is there.

### Notes

The index is rebuilt on construction from whatever the underlying
collection already contains (so the wrapper is safe to re-wrap a persisted
collection across process restarts).

After a change made directly in the underlying collection, call [`reindex()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.TimeIndexedCollection.reindex).
Until then [`query_window()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.TimeIndexedCollection.query_window) does not see it, and [`search_window()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.TimeIndexedCollection.search_window) can miss
it on a database that compares numbers only.

Documents stored without `epoch_field` (by an earlier version, or directly) are
found too, but while there are any, [`search_window()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.TimeIndexedCollection.search_window) filters the results itself.
`reindex(write=True)` adds the number to them.

#### *property* base *: [MutableMapping](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)*

The wrapped underlying collection.

#### query_window(start=None, end=None, `*`, filt=None)

Yield documents with `start <= ts < end`, in chronological order.

`start` / `end` may be `None` for half-open infinity. `filt` is
an optional MongoDB-style predicate applied to document metadata,
evaluated client-side (so it works on any backend).

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`Document`](_autosummary/vd.base.html.md#vd.base.Document)]

#### reindex(`*`, write=False)

Force-rebuild the in-memory time index from the underlying collection.

With `write=True`, also store the time as a number in the documents that lack
it (each is written again, with the vector it has; nothing else changes).

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### search_window(query, `*`, start=None, end=None, limit=10, filt=None, \*\*kwargs)

Semantic search restricted to a time window.

The database filters on `epoch_field`, when every document has it, and on the
ISO text too where it can compare text, for a document that was changed directly
in it. Otherwise the window is applied to the results, reading on until `limit`
are found: as exact, but slower.

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

#### time_range()

Return `(min_ts, max_ts)` as aware datetimes, or None if empty.

```pycon
>>> from vd import connect, Document
>>> import hashlib
>>> emb = lambda t: [b/128.0-1.0 for b in hashlib.md5(t.encode()).digest()[:4]]
>>> col = connect('memory', embedder=emb).create_collection('t')
>>> t = TimeIndexedCollection(col)
>>> t['a'] = Document(id='a', text='x', metadata={'ts': '2025-01-01'})
>>> t['b'] = Document(id='b', text='y', metadata={'ts': '2025-03-01'})
>>> [d.isoformat() for d in t.time_range()]
['2025-01-01T00:00:00+00:00', '2025-03-01T00:00:00+00:00']
```

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)]]

#### window_iter(window='1d', \*, start=None, end=None, reducer=<function count_docs>, skip_empty=False, align=True)

Yield `(window_start, window_end, reducer_value)` over fixed windows.

* **Parameters:**
  * **window** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`timedelta`](https://docs.python.org/3/library/datetime.html#datetime.timedelta), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float)]) – Window size. See [`parse_window()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.parse_window) for accepted forms.
  * **start** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Override the data range. Default: actual min/max ts in the index.
  * **end** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Override the data range. Default: actual min/max ts in the index.
  * **reducer** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`Document`](_autosummary/vd.base.html.md#vd.base.Document)]], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Callable taking the iterable of in-window `Document` objects. Default
    is [`count_docs()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.count_docs). See also [`mean_vector()`](_autosummary/vd.time_indexed.html.md#vd.time_indexed.mean_vector).
  * **skip_empty** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, omit windows that contained zero documents.
  * **align** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True (default), align `start` to the previous midnight (for
    daily windows) or to `window`-rounded boundary so downstream
    joins are clean. If False, use the literal `start`.
* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]

### *class* vd.time_indexed.WindowSlice(start, end)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A time window: `[start, end)`.

### vd.time_indexed.count_docs(docs)

`len` reducer that also handles generator inputs.

```pycon
>>> count_docs(iter([1, 2, 3]))
3
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### vd.time_indexed.mean_vector(docs)

Element-wise mean of document embeddings. `None` if empty / no vectors.

```pycon
>>> from vd.base import Document
>>> mean_vector([
...     Document(id='a', text='', vector=[1.0, 2.0]),
...     Document(id='b', text='', vector=[3.0, 4.0]),
... ])
[2.0, 3.0]
>>> mean_vector([]) is None
True
```

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]

### vd.time_indexed.parse_window(window)

Parse a window spec into a `timedelta`.

Strings use a trailing unit char: `"1d"`, `"4h"`, `"30m"`, `"15s"`,
`"1w"`. Numbers are treated as seconds. A `timedelta` is returned as-is.

```pycon
>>> parse_window('1d') == timedelta(days=1)
True
>>> parse_window('4h') == timedelta(hours=4)
True
>>> parse_window(3600) == timedelta(hours=1)
True
```

* **Return type:**
  [`timedelta`](https://docs.python.org/3/library/datetime.html#datetime.timedelta)

### vd.time_indexed.to_datetime(ts)

Coerce a timestamp-like value into a tz-aware UTC `datetime`.

Accepts ISO-8601 strings (with or without timezone), date-only strings
(`"2025-03-13"`), epoch seconds (int or float), and `datetime` objects.
Naive datetimes / strings are assumed UTC.

```pycon
>>> to_datetime('2025-03-13T09:00:00').isoformat()
'2025-03-13T09:00:00+00:00'
>>> to_datetime('2025-03-13').isoformat()
'2025-03-13T00:00:00+00:00'
>>> to_datetime(1741856400).isoformat()
'2025-03-13T09:00:00+00:00'
>>> to_datetime('2025-03-13T10:00:00+01:00').isoformat()
'2025-03-13T09:00:00+00:00'
```

* **Return type:**
  [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime)

### vd.time_indexed.to_iso(ts)

ISO-8601 (UTC) string suitable for cross-backend metadata storage.

```pycon
>>> to_iso('2025-03-13T09:00:00')
'2025-03-13T09:00:00+00:00'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/vd.util.html.md

# vd.util

The backend registry, the [`connect()`](_autosummary/vd.util.html.md#vd.util.connect) factory, and small shared utilities.

This module is intentionally thin. It owns three things:

- the **registry** mapping a backend name (`"chroma"`, `"qdrant"`, …) to
  its adapter [`Client`](_autosummary/vd.base.html.md#vd.base.Client) class, via the [`register_backend()`](_autosummary/vd.util.html.md#vd.util.register_backend)
  decorator;
- [`connect()`](_autosummary/vd.util.html.md#vd.util.connect), the one entry point users call to get a client;
- backend-agnostic helpers: document-input normalization, search-result
  `egress` functions, and vector math.

Everything *descriptive* about a backend (pip package, license, docs URLs,
deployment archetype, setup checks) lives in [`vd.providers`](_autosummary/vd.html.md#vd.providers) and its
data file, not here.

### Functions

| [`connect`](_autosummary/vd.util.html.md#vd.util.connect)(backend, \*[, embedder])                   | Connect to a vector database backend and return its [`Client`](_autosummary/vd.base.html.md#vd.base.Client).   |
|-----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| [`cosine_similarity`](_autosummary/vd.util.html.md#vd.util.cosine_similarity)(vec1, vec2)                      | Cosine similarity of two vectors (1.0 identical, 0.0 orthogonal).                                                             |
| [`euclidean_distance`](_autosummary/vd.util.html.md#vd.util.euclidean_distance)(vec1, vec2)                     | Euclidean (L2) distance between two vectors.                                                                                  |
| [`get_backend`](_autosummary/vd.util.html.md#vd.util.get_backend)(name)                                  | Return the adapter [`Client`](_autosummary/vd.base.html.md#vd.base.Client) class registered under `name`.      |
| [`id_and_score`](_autosummary/vd.util.html.md#vd.util.id_and_score)(result)                               | Egress: keep `(id, score)`.                                                                                                   |
| [`id_only`](_autosummary/vd.util.html.md#vd.util.id_only)(result)                                    | Egress: keep only the document id.                                                                                            |
| [`id_text_score`](_autosummary/vd.util.html.md#vd.util.id_text_score)(result)                              | Egress: keep `(id, text, score)`.                                                                                             |
| [`list_backends`](_autosummary/vd.util.html.md#vd.util.list_backends)()                                    | Return the names of all backends with a registered (importable) adapter.                                                      |
| [`mean_vector`](_autosummary/vd.util.html.md#vd.util.mean_vector)(vectors)                               | Component-wise mean of a non-empty iterable of equal-length vectors.                                                          |
| [`normalize_document_input`](_autosummary/vd.util.html.md#vd.util.normalize_document_input)(doc_input, \*[, auto_id]) | Normalize a flexible document input to a [`Document`](_autosummary/vd.base.html.md#vd.base.Document).          |
| [`register_backend`](_autosummary/vd.util.html.md#vd.util.register_backend)(name)                             | Class decorator: register an adapter [`Client`](_autosummary/vd.base.html.md#vd.base.Client) under `name`.     |
| [`text_only`](_autosummary/vd.util.html.md#vd.util.text_only)(result)                                  | Egress: keep only the text.                                                                                                   |

### vd.util.connect(backend, `*`, embedder=None, \*\*backend_kwargs)

Connect to a vector database backend and return its [`Client`](_autosummary/vd.base.html.md#vd.base.Client).

This is the single entry point of `vd`. Switching vector databases is a
one-argument change here.

* **Parameters:**
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Backend name: `"memory"`, `"chroma"`, `"qdrant"`, `"faiss"`,
    `"lancedb"`, `"sqlite_vec"`, `"duckdb"`, `"pgvector"`,
    `"pinecone"`, … Run [`vd.list_backends()`](_autosummary/vd.html.md#vd.list_backends) for what is installed.
  * **embedder** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]]]) – A `text -> vector` function. Supply it only if you want the
    *convenience* of passing raw text to `collection[key] = "text"` and
    `collection.search("query text")`. `vd` never embeds on its own —
    with no embedder, pass [`Document`](_autosummary/vd.base.html.md#vd.base.Document) objects with vectors
    and pre-computed query vectors.
  * **\*\*backend_kwargs** – Backend-specific connection options (`persist_directory`, `url`,
    `api_key`, `path`, …). See each adapter’s docstring.
* **Returns:**
  A connected client — a `Mapping` of collection name to collection.
* **Return type:**
  [`Client`](_autosummary/vd.base.html.md#vd.base.Client)

### Examples

```pycon
>>> client = connect('memory')
>>> client = connect('chroma', persist_directory='./db')
>>> client = connect('qdrant', url='http://localhost:6333')
```

### vd.util.cosine_similarity(vec1, vec2)

Cosine similarity of two vectors (1.0 identical, 0.0 orthogonal).

### Examples

```pycon
>>> cosine_similarity([1.0, 0.0], [1.0, 0.0])
1.0
>>> cosine_similarity([1.0, 0.0], [0.0, 1.0])
0.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### vd.util.euclidean_distance(vec1, vec2)

Euclidean (L2) distance between two vectors.

### Examples

```pycon
>>> euclidean_distance([1.0, 0.0], [1.0, 0.0])
0.0
```

* **Return type:**
  [`float`](https://docs.python.org/3/builtins/functions.html#float)

### vd.util.get_backend(name)

Return the adapter [`Client`](_autosummary/vd.base.html.md#vd.base.Client) class registered under `name`.

* **Raises:**
  * [**BackendNotInstalledError**](_autosummary/vd.html.md#vd.BackendNotInstalledError) – If `name` is a known backend whose client library is not installed.
  * [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If `name` is not a known backend at all.
* **Return type:**
  [`type`](https://docs.python.org/3/builtins/functions.html#type)

### vd.util.id_and_score(result)

Egress: keep `(id, score)`.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### vd.util.id_only(result)

Egress: keep only the document id.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### vd.util.id_text_score(result)

Egress: keep `(id, text, score)`.

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`float`](https://docs.python.org/3/builtins/functions.html#float)]

### vd.util.list_backends()

Return the names of all backends with a registered (importable) adapter.

Imports every installed adapter first (seconds, with several SDKs installed):
adapters are otherwise loaded only when a backend is resolved by name.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### vd.util.mean_vector(vectors)

Component-wise mean of a non-empty iterable of equal-length vectors.

### Examples

```pycon
>>> mean_vector([[0.0, 2.0], [2.0, 4.0]])
[1.0, 3.0]
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`float`](https://docs.python.org/3/builtins/functions.html#float)]

### vd.util.normalize_document_input(doc_input, `*`, auto_id=True)

Normalize a flexible document input to a [`Document`](_autosummary/vd.base.html.md#vd.base.Document).

Accepted shapes: a [`Document`](_autosummary/vd.base.html.md#vd.base.Document); a `str` (just text); a
tuple `(text, id)`, `(text, metadata)`, or `(text, id, metadata)`.

* **Parameters:**
  * **doc_input** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple), [`Document`](_autosummary/vd.base.html.md#vd.base.Document)]) – The input to normalize.
  * **auto_id** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – When the input carries no id, generate one (vs. leaving it empty).
* **Return type:**
  [`Document`](_autosummary/vd.base.html.md#vd.base.Document)

### Examples

```pycon
>>> normalize_document_input(("Hello", "doc1")).id
'doc1'
>>> normalize_document_input(("Hello", {"k": "v"})).metadata
{'k': 'v'}
>>> normalize_document_input("Hello world").id.startswith('doc_')
True
```

### vd.util.register_backend(name)

Class decorator: register an adapter [`Client`](_autosummary/vd.base.html.md#vd.base.Client) under `name`.

### Examples

```pycon
>>> from vd.base import AbstractClient
>>> @register_backend('example')
... class ExampleClient(AbstractClient):
...     ...
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`type`](https://docs.python.org/3/builtins/functions.html#type)], [`type`](https://docs.python.org/3/builtins/functions.html#type)]

### vd.util.text_only(result)

Egress: keep only the text. `>>> text_only({'text': 'hi'})` -> `'hi'`.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# ai-agents.html.md

# For AI agents

`vd` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `vd-add-backend`

Developer skill for implementing a new vector-database backend in the vd package. Use when adding, refactoring, or reviewing a vd backend adapter (qdrant, pinecone, weaviate, lancedb, pgvector, faiss, etc.) — covers the AbstractClient/AbstractCollection raw-primitive contract, filter handling, capability protocols, the escape hatch, and the provider registry. Trigger on “add a backend to vd”, “implement the X backend”, “vd adapter”.

```bash
gh skill install i2mint/vd vd-add-backend --agent claude-code
```

Source: [`vd/data/skills/vd-add-backend`](https://github.com/i2mint/vd/tree/HEAD/vd/data/skills/vd-add-backend) (bundled with the pip package).

### `vd-backend-choose`

Backend-selection tooling for the vd package. Use this skill when the user is picking a vector database with vd, asks “which backend should I use”, compares backends, or weighs persistence / cloud / cost / hybrid search / async / scale / license trade-offs. For installing, starting and verifying the chosen backend (pip, Docker, API keys), use vd-setup-backend.

```bash
gh skill install i2mint/vd vd-backend-choose --agent claude-code
```

Source: [`vd/data/skills/vd-backend-choose`](https://github.com/i2mint/vd/tree/HEAD/vd/data/skills/vd-backend-choose) (bundled with the pip package).

### `vd-ingest`

Corpus-ingestion tooling for the vd package. Use this skill when the user has documents, files, articles, or long text they need to load into a vd collection — including cleaning text, splitting it into chunks, attaching metadata, and adding the result in batches. Trigger on requests like “load these docs into a vector DB”, “chunk this text”, “preprocess before embedding”, or “bulk insert”.

```bash
gh skill install i2mint/vd vd-ingest --agent claude-code
```

Source: [`vd/data/skills/vd-ingest`](https://github.com/i2mint/vd/tree/HEAD/vd/data/skills/vd-ingest) (bundled with the pip package).

### `vd-ops`

Operational tooling for the vd package. Use this skill when the user is managing a vd collection beyond reads/writes — exporting or importing data (JSONL / JSON / directory), migrating between backends, computing collection statistics, finding duplicates / outliers, validating integrity, running health checks, benchmarking search or insert latency, or driving any of the above from the `vd` CLI.

```bash
gh skill install i2mint/vd vd-ops --agent claude-code
```

Source: [`vd/data/skills/vd-ops`](https://github.com/i2mint/vd/tree/HEAD/vd/data/skills/vd-ops) (bundled with the pip package).

### `vd-quickstart`

Vector-search tooling for the vd package. Use this skill when the user wants to do semantic / vector search in Python with the vd package — connecting to a backend, creating a collection, adding documents, and running a query. Also trigger on mentions of “vector database”, “embeddings + search”, or any time the user imports `vd` for a new task and needs the basic happy-path setup.

```bash
gh skill install i2mint/vd vd-quickstart --agent claude-code
```

Source: [`vd/data/skills/vd-quickstart`](https://github.com/i2mint/vd/tree/HEAD/vd/data/skills/vd-quickstart) (bundled with the pip package).

### `vd-search`

Advanced-search tooling for the vd package. Use this skill when the user goes beyond a single basic .search() call with vd — metadata filters with MongoDB-style operators, hybrid (keyword + vector) search, BM25, multi-query searches, reciprocal rank fusion, finding documents similar to an existing one, deduplicating result sets, or searching by a pre-computed query vector.

```bash
gh skill install i2mint/vd vd-search --agent claude-code
```

Source: [`vd/data/skills/vd-search`](https://github.com/i2mint/vd/tree/HEAD/vd/data/skills/vd-search) (bundled with the pip package).

### `vd-setup-backend`

Install, start and verify a vector database for the vd package. Use this skill when the user needs to get a backend running — pip-installing a client, starting a server with Docker, setting cloud credentials (API keys, URIs, env vars), connecting vd to it, and smoke-testing the connection. Also trigger on BackendNotInstalledError, “connection refused” on a vector DB port, “how do I run qdrant / pgvector / redis / elasticsearch / milvus locally”, or “vd.connect fails”. For choosing which backend to use, see vd-backend-choose.

```bash
gh skill install i2mint/vd vd-setup-backend --agent claude-code
```

Source: [`vd/data/skills/vd-setup-backend`](https://github.com/i2mint/vd/tree/HEAD/vd/data/skills/vd-setup-backend) (bundled with the pip package).

The bundled skills are also on disk after `pip install vd`, under the package’s `data/skills/` directory; link them into an agent without network access with `skill link-skills <that directory>`.

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/i2mint/vd/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://i2mint.github.io/vd/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`vd.md`](https://i2mint.github.io/vd/vd.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://i2mint.github.io/vd/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-29 19:32 UTC** from commit 055f6c2 on branch master, for **vd 0.2.43** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.2.43) is behind the latest release on PyPI (0.2.44): `pip install vd` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 055f6c2eb21f454d94df84d83e21954de1aae3a9 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/vd             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/vd                                                                     |
| Run          | 52597067960                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 055f6c2eb21f454d94df84d83e21954de1aae3a9 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #006d6b                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.2.44, newer than the documented version (0.2.43).

## Reproduce

```bash
git clone https://github.com/i2mint/vd && cd vd
git checkout 055f6c2eb21f454d94df84d83e21954de1aae3a9
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


