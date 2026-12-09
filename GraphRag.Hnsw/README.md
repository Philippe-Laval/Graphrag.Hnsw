## Introduction

This is a self-contained, in-memory HNSW implementation targeting .NET 10+ / C# 14. 
It follows the core HNSW design: randomly assigned hierarchical levels, 
greedy traversal on upper layers, efConstruction candidate exploration during insertion, 
and configurable efSearch during queries. 
The original HNSW paper describes this layered proximity-graph approach 
and its neighbor-selection heuristic. (https://arxiv.org/abs/1603.09320)


## Important production considerations

This implementation is suitable as a clear foundation, but a large production index would usually add:

- **SIMD-accelerated distance calculations**, using `System.Numerics.Vector<T>` or hardware intrinsics.
- **Normalized vectors at ingestion** for faster cosine distance.
- Persistence with an explicit, versioned binary format.
- Deletion support using tombstones, followed by periodic rebuilding.
- Allocation reduction through pooled visited sets and reusable priority queues.
- Sharding for indexes too large for a single process.
- Recall benchmarks against exact brute-force search before selecting `M`, `efConstruction`, and `efSearch`.
- Crash-safe insertion or copy-on-write graph snapshots.

HNSW is approximate: increasing `efSearch` generally improves recall while increasing query cost, and increasing `efConstruction` generally improves graph quality while increasing index-build cost. The layered graph and diversified-neighbor selection are central features of the published algorithm. [https://arxiv.org/abs/1603.09320](https://arxiv.org/abs/1603.09320)

## Implementation roadmap

We have implemented the different versions of HNSW in separate projects, each adding new features:

### GraphRag.Hnsw : Initial implementation of HNSW with basic insertion and search.

### GraphRag.Hnsw2 : Persistence with an explicit, versioned binary format.

The cleanest design is to persist the graph separately from application-specific values, using a pluggable codec for T.

The format below provides:
- A fixed magic header.
- An explicit format version.
- Explicit little-endian encoding.
- Distance-metric identification.
- Persisted HNSW configuration and PRNG state.
- Node vectors, values, hierarchy levels, and adjacency lists.
- CRC-32 corruption detection.
- Defensive limits when loading untrusted or damaged files.
- Atomic-style save-to-temp-then-replace for file paths.
 
### GraphRag.Hnsw3 : Deletion support using tombstones, followed by periodic rebuilding.


In an HNSW index, deleting a node physically is awkward because other nodes may point to it from multiple graph layers. Removing it immediately means repairing many connections while preserving graph quality.

A common solution is **tombstones plus periodic rebuilding**.

### Tombstones

A tombstone marks a node as logically deleted without immediately removing it from the graph.

For example:

```csharp
private sealed class Node
{
    public bool IsDeleted { get; set; }

    // Vector, value, neighbors, etc.
}
```

Deletion becomes cheap:

```csharp
public bool Delete(int nodeId)
{
    _lock.EnterWriteLock();

    try
    {
        if ((uint)nodeId >= (uint)_nodes.Count)
        {
            return false;
        }

        Node node = _nodes[nodeId];

        if (node.IsDeleted)
        {
            return false;
        }

        node.IsDeleted = true;
        return true;
    }
    finally
    {
        _lock.ExitWriteLock();
    }
}
```

During search, deleted nodes may still be traversed because they can help reach other parts of the graph, but they are excluded from returned results.

Conceptually:

```csharp
if (!node.IsDeleted)
{
    results.Add(node);
}
```

So a tombstoned node is:

- still present in memory,
- still connected to neighbors,
- still usable for graph navigation,
- but invisible to users.

This is similar to deleting a row in a database by setting `IsDeleted = true`.

### Why keep deleted nodes during traversal?

Suppose the graph looks like this:

```text
A -> B -> C -> D
```

If `B` is deleted and immediately removed without repairing connections, `A` may no longer provide a path to `C` and `D`.

With a tombstone:

```text
A -> [B deleted] -> C -> D
```

The search can pass through `B`, but never return it as a result.

### Periodic rebuilding

Tombstones accumulate over time. Eventually they cause problems:

- memory remains occupied,
- searches visit deleted nodes,
- graph connectivity may become less efficient,
- persisted files contain obsolete records,
- deleted vectors still contribute to traversal cost.

A rebuild creates a fresh index containing only active nodes:

```csharp
var rebuilt = new HnswIndex<T>(
    oldIndex.Dimensions,
    distanceMetric,
    options);

foreach (Node node in oldIndex.ActiveNodes)
{
    rebuilt.Add(node.Value, node.Vector);
}
```

Then the old index is replaced with the rebuilt one.

```text
Old index:
10,000 nodes
2,500 tombstoned
7,500 active

Rebuilt index:
7,500 nodes
0 tombstoned
```

The rebuild also recalculates the graph connections, which can improve search quality.

### When should rebuilding happen?

Typical triggers include:

- tombstones exceed 10–30% of all nodes,
- search latency rises noticeably,
- memory usage becomes excessive,
- a maintenance window occurs,
- a fixed number of deletions has accumulated.

For example:

```csharp
double deletedRatio =
    (double)DeletedCount / Count;

if (deletedRatio >= 0.20)
{
    Rebuild();
}
```

There is no universal threshold. It depends on index size, workload, latency requirements, and how expensive rebuilding is.

### Safe production pattern

A common production approach is:

1. Continue serving searches from the current index.
2. Build a new index in the background from active nodes.
3. Save the new index.
4. Atomically swap the active index reference.
5. Dispose of the old index after ongoing readers finish.

Conceptually:

```csharp
HnswIndex<T> newIndex = BuildFromActiveNodes(oldIndex);

HnswIndex<T> previous =
    Interlocked.Exchange(ref _activeIndex, newIndex);

previous.Dispose();
```

In a real application, disposal must wait until no queries are still using the old instance, usually through reference counting, leases, or immutable snapshots.

### The main trade-off

Tombstones make deletion:

- fast,
- simple,
- safe for graph connectivity.

But they postpone cleanup.

Periodic rebuilding provides that cleanup, at the cost of:

- CPU usage,
- temporary extra memory,
- temporary extra disk space,
- rebuild time.

So the pattern is essentially:

> Mark deletions cheaply now, clean them up efficiently in batches later.

The implementation below uses logical deletion:
- Deleted nodes remain traversable.
- Deleted nodes are never returned by searches.
- New insertions do not connect to deleted nodes.
- Rebuild() produces a compact index containing only active nodes.
- Rebuilding returns an old-ID → new-ID mapping.
- Persistence stores tombstone state using format version 2 while still loading version 1 files.

### GraphRag.Hnsw4 : SIMD-accelerated distance calculations, using System.Numerics.Vector<T>

Replace the scalar distance implementations with the SIMD-aware versions below. Vector<float> automatically uses the widest SIMD implementation available to the runtime and falls back safely when hardware acceleration is unavailable.



## Ideas generated by LLM ;-)

- GraphRag.Hnsw4 : Allocation reduction through pooled visited sets and reusable priority queues.
- GraphRag.Hnsw5 : Sharding for indexes too large for a single process.
- GraphRag.Hnsw6 : SIMD-accelerated distance calculations, using `System.Numerics.Vector<T>` or hardware intrinsics.
- GraphRag.Hnsw7 : Normalized vectors at ingestion for faster cosine distance.
- GraphRag.Hnsw8 : Crash-safe insertion or copy-on-write graph snapshots.
- GraphRag.Hnsw9 : Recall benchmarks against exact brute-force search before selecting `M`, `efConstruction`, and `efSearch`.
- GraphRag.Hnsw10 : Additional optimizations and features for production use.
- GraphRag.Hnsw11 : Further improvements and refinements based on user feedback and performance testing.
- GraphRag.Hnsw12 : Integration with other machine learning libraries and frameworks for enhanced functionality.
- GraphRag.Hnsw13 : Support for distributed computing environments and cloud-based deployments.
- GraphRag.Hnsw14 : Advanced indexing techniques for large-scale datasets and high-dimensional spaces.
- GraphRag.Hnsw15 : Enhanced visualization tools for graph structure and query performance analysis.
- GraphRag.Hnsw16 : Implementation of additional distance metrics and similarity measures for diverse applications.
- GraphRag.Hnsw17 : Continuous performance monitoring and automated tuning of parameters for optimal results.
- GraphRag.Hnsw18 : User-friendly APIs and documentation for easier integration into existing projects.
- GraphRag.Hnsw19 : Community-driven improvements and contributions for ongoing development and support.
- GraphRag.Hnsw20 : Exploration of novel algorithms and techniques for further enhancing HNSW performance and capabilities.
- GraphRag.Hnsw21 : Implementation of advanced search strategies and heuristics for improved query efficiency.
- 


