
# What is "Deletion support using tombstones, followed by periodic rebuilding"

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

# Implementation of logical deletion in HNSW

The implementation below uses **logical deletion**:

- Deleted nodes remain traversable.
- Deleted nodes are never returned by searches.
- New insertions do not connect to deleted nodes.
- `Rebuild()` produces a compact index containing only active nodes.
- Rebuilding returns an old-ID → new-ID mapping.
- Persistence stores tombstone state using format version 2 while still loading version 1 files.

## 1. Add deletion state and counters

Add these fields to `HnswIndex<T>`:

```csharp
private int _activeCount;
private int _deletedCount;
```

Add these properties:

```csharp
public int Count
{
    get
    {
        ThrowIfDisposed();

        _lock.EnterReadLock();

        try
        {
            return _nodes.Count;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }
}

/// <summary>
/// Number of nodes that have not been logically deleted.
/// </summary>
public int ActiveCount
{
    get
    {
        ThrowIfDisposed();

        _lock.EnterReadLock();

        try
        {
            return _activeCount;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }
}

/// <summary>
/// Number of logically deleted nodes.
/// </summary>
public int DeletedCount
{
    get
    {
        ThrowIfDisposed();

        _lock.EnterReadLock();

        try
        {
            return _deletedCount;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }
}

public double DeletedRatio
{
    get
    {
        ThrowIfDisposed();

        _lock.EnterReadLock();

        try
        {
            return _nodes.Count == 0
                ? 0
                : (double)_deletedCount / _nodes.Count;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }
}
```

In `Add`, increment the active count immediately after adding the new node:

```csharp
_nodes.Add(newNode);
_activeCount++;
```

Because insertion currently mutates the graph after appending the node, also make the count rollback-safe:

```csharp
public int Add(T value, ReadOnlySpan<float> vector)
{
    ThrowIfDisposed();
    ValidateVector(vector);

    var vectorCopy = vector.ToArray();
    ValidateFinite(vectorCopy);

    _lock.EnterWriteLock();

    Node? newNode = null;

    try
    {
        int nodeId = _nodes.Count;
        int nodeLevel = GenerateRandomLevel();

        newNode = new Node(
            nodeId,
            value,
            vectorCopy,
            nodeLevel);

        _nodes.Add(newNode);
        _activeCount++;

        if (_entryPointId < 0)
        {
            _entryPointId = nodeId;
            _maxLevel = nodeLevel;
            return nodeId;
        }

        int entryPoint = _entryPointId;
        int previousMaxLevel = _maxLevel;

        for (int layer = previousMaxLevel;
             layer > nodeLevel;
             layer--)
        {
            entryPoint = GreedySearchLayer(
                vectorCopy,
                entryPoint,
                layer);
        }

        int firstConnectionLayer = Math.Min(
            nodeLevel,
            previousMaxLevel);

        for (int layer = firstConnectionLayer;
             layer >= 0;
             layer--)
        {
            List<NodeDistance> candidates = SearchLayer(
                vectorCopy,
                entryPoint,
                _options.EfConstruction,
                layer,
                includeDeletedResults: false);

            int maximumConnections =
                GetMaximumConnections(layer);

            List<NodeDistance> selected =
                SelectNeighborsHeuristic(
                    vectorCopy,
                    candidates,
                    maximumConnections);

            ConnectNodeAtLayer(
                newNode,
                selected,
                layer);

            if (candidates.Count > 0)
            {
                entryPoint = candidates[0].NodeId;
            }
        }

        if (nodeLevel > previousMaxLevel)
        {
            _entryPointId = nodeId;
            _maxLevel = nodeLevel;
        }

        return nodeId;
    }
    catch
    {
        // This handles failures that occur before any other node has been
        // connected to the newly appended node.
        if (newNode is not null &&
            newNode.Id == _nodes.Count - 1 &&
            !HasAnyConnections(newNode))
        {
            _nodes.RemoveAt(_nodes.Count - 1);
            _activeCount--;
        }

        throw;
    }
    finally
    {
        _lock.ExitWriteLock();
    }
}

private static bool HasAnyConnections(Node node)
{
    for (int layer = 0;
         layer < node.Neighbors.Length;
         layer++)
    {
        if (node.Neighbors[layer].Count > 0)
        {
            return true;
        }
    }

    return false;
}
```

## 2. Add the tombstone flag to `Node`

Replace the `Node` class with:

```csharp
private sealed class Node
{
    public Node(
        int id,
        T value,
        float[] vector,
        int level,
        bool isDeleted = false)
    {
        Id = id;
        Value = value;
        Vector = vector;
        Level = level;
        IsDeleted = isDeleted;

        Neighbors = new List<int>[level + 1];

        for (int layer = 0;
             layer <= level;
             layer++)
        {
            Neighbors[layer] = [];
        }
    }

    public int Id { get; }

    public T Value { get; }

    public float[] Vector { get; }

    public int Level { get; }

    public List<int>[] Neighbors { get; }

    public bool IsDeleted { get; set; }
}
```

## 3. Add deletion methods

```csharp
/// <summary>
/// Logically deletes a node.
///
/// The node remains in the graph and may still be traversed during search,
/// but it will not be returned as a result or selected as a new neighbor.
/// </summary>
/// <returns>
/// True when the node was deleted; false when it did not exist or had
/// already been deleted.
/// </returns>
public bool Delete(int nodeId)
{
    ThrowIfDisposed();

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
        _activeCount--;
        _deletedCount++;

        return true;
    }
    finally
    {
        _lock.ExitWriteLock();
    }
}

public bool IsDeleted(int nodeId)
{
    ThrowIfDisposed();

    _lock.EnterReadLock();

    try
    {
        if ((uint)nodeId >= (uint)_nodes.Count)
        {
            throw new ArgumentOutOfRangeException(
                nameof(nodeId),
                nodeId,
                "The node does not exist.");
        }

        return _nodes[nodeId].IsDeleted;
    }
    finally
    {
        _lock.ExitReadLock();
    }
}
```

An optional restoration operation:

```csharp
/// <summary>
/// Makes a logically deleted node visible again.
///
/// Its original graph edges are retained, so restoration is inexpensive.
/// </summary>
public bool Restore(int nodeId)
{
    ThrowIfDisposed();

    _lock.EnterWriteLock();

    try
    {
        if ((uint)nodeId >= (uint)_nodes.Count)
        {
            return false;
        }

        Node node = _nodes[nodeId];

        if (!node.IsDeleted)
        {
            return false;
        }

        node.IsDeleted = false;
        _deletedCount--;
        _activeCount++;

        return true;
    }
    finally
    {
        _lock.ExitWriteLock();
    }
}
```

## 4. Make value retrieval tombstone-aware

Replace `TryGetValue` with:

```csharp
public bool TryGetValue(
    int nodeId,
    [MaybeNullWhen(false)] out T value,
    bool includeDeleted = false)
{
    ThrowIfDisposed();

    _lock.EnterReadLock();

    try
    {
        if ((uint)nodeId >= (uint)_nodes.Count)
        {
            value = default;
            return false;
        }

        Node node = _nodes[nodeId];

        if (node.IsDeleted && !includeDeleted)
        {
            value = default;
            return false;
        }

        value = node.Value;
        return true;
    }
    finally
    {
        _lock.ExitReadLock();
    }
}
```

Replace `TryGetVector` with:

```csharp
public bool TryGetVector(
    int nodeId,
    [NotNullWhen(true)] out float[]? vector,
    bool includeDeleted = false)
{
    ThrowIfDisposed();

    _lock.EnterReadLock();

    try
    {
        if ((uint)nodeId >= (uint)_nodes.Count)
        {
            vector = null;
            return false;
        }

        Node node = _nodes[nodeId];

        if (node.IsDeleted && !includeDeleted)
        {
            vector = null;
            return false;
        }

        vector = (float[])node.Vector.Clone();
        return true;
    }
    finally
    {
        _lock.ExitReadLock();
    }
}
```

## 5. Update `SearchLayer`

Deleted nodes must remain in the candidate queue for navigation, but they normally must not occupy result slots.

Replace `SearchLayer` with:

```csharp
private List<NodeDistance> SearchLayer(
    ReadOnlySpan<float> query,
    int entryPointId,
    int ef,
    int layer,
    bool includeDeletedResults)
{
    var visited = new HashSet<int>();

    // Closest candidate is dequeued first.
    var candidates = new PriorityQueue<int, float>();

    // Farthest accepted result is dequeued first.
    // Priorities are negated distances.
    var results = new PriorityQueue<int, float>();

    float entryDistance = Distance(
        query,
        _nodes[entryPointId].Vector);

    visited.Add(entryPointId);
    candidates.Enqueue(entryPointId, entryDistance);

    Node entryNode = _nodes[entryPointId];

    if (includeDeletedResults || !entryNode.IsDeleted)
    {
        results.Enqueue(entryPointId, -entryDistance);
    }

    while (candidates.TryDequeue(
               out int candidateId,
               out float candidateDistance))
    {
        float worstResultDistance =
            GetWorstDistance(results);

        if (results.Count >= ef &&
            candidateDistance > worstResultDistance)
        {
            break;
        }

        Node candidate = _nodes[candidateId];

        if (layer > candidate.Level)
        {
            continue;
        }

        List<int> neighbors =
            candidate.Neighbors[layer];

        for (int i = 0;
             i < neighbors.Count;
             i++)
        {
            int neighborId = neighbors[i];

            if (!visited.Add(neighborId))
            {
                continue;
            }

            Node neighbor = _nodes[neighborId];

            float neighborDistance = Distance(
                query,
                neighbor.Vector);

            // Tombstoned nodes are still traversable.
            candidates.Enqueue(
                neighborId,
                neighborDistance);

            bool mayBeResult =
                includeDeletedResults ||
                !neighbor.IsDeleted;

            if (!mayBeResult)
            {
                continue;
            }

            worstResultDistance =
                GetWorstDistance(results);

            if (results.Count < ef ||
                neighborDistance < worstResultDistance)
            {
                results.Enqueue(
                    neighborId,
                    -neighborDistance);

                if (results.Count > ef)
                {
                    results.Dequeue();
                }
            }
        }
    }

    var ordered =
        new List<NodeDistance>(results.Count);

    while (results.TryDequeue(
               out int nodeId,
               out float negativeDistance))
    {
        ordered.Add(
            new NodeDistance(
                nodeId,
                -negativeDistance));
    }

    ordered.Sort(static (left, right) =>
        left.Distance.CompareTo(right.Distance));

    return ordered;
}
```

This version intentionally adds deleted nodes to `candidates`, but not to `results`.

## 6. Update `Search`

Replace the call to `SearchLayer` with:

```csharp
List<NodeDistance> nearest = SearchLayer(
    query,
    entryPoint,
    effectiveEfSearch,
    layer: 0,
    includeDeletedResults: false);
```

The complete search method becomes:

```csharp
public IReadOnlyList<HnswSearchResult<T>> Search(
    ReadOnlySpan<float> query,
    int k,
    int? efSearch = null)
{
    ThrowIfDisposed();
    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

    ValidateVector(query);
    ValidateFinite(query);

    int effectiveEfSearch =
        efSearch ?? _options.DefaultEfSearch;

    if (effectiveEfSearch < k)
    {
        effectiveEfSearch = k;
    }

    _lock.EnterReadLock();

    try
    {
        if (_entryPointId < 0 ||
            _activeCount == 0)
        {
            return [];
        }

        int entryPoint = _entryPointId;

        // Deleted entry points remain usable for navigation.
        for (int layer = _maxLevel;
             layer > 0;
             layer--)
        {
            entryPoint = GreedySearchLayer(
                query,
                entryPoint,
                layer);
        }

        List<NodeDistance> nearest = SearchLayer(
            query,
            entryPoint,
            effectiveEfSearch,
            layer: 0,
            includeDeletedResults: false);

        int resultCount = Math.Min(
            k,
            nearest.Count);

        var results =
            new HnswSearchResult<T>[resultCount];

        for (int i = 0;
             i < resultCount;
             i++)
        {
            NodeDistance match = nearest[i];
            Node node = _nodes[match.NodeId];

            results[i] =
                new HnswSearchResult<T>(
                    node.Id,
                    node.Value,
                    match.Distance);
        }

        return results;
    }
    finally
    {
        _lock.ExitReadLock();
    }
}
```

## 7. Avoid connecting new nodes to tombstones

Insertion already uses:

```csharp
includeDeletedResults: false
```

However, pruning may retain old deleted connections. That is useful for navigation, so it should not automatically remove them.

When selecting connections for a newly inserted node, only active candidates are returned by `SearchLayer`, so no additional change is required.

Update any other call to `SearchLayer`, such as insertion, to include the new argument:

```csharp
List<NodeDistance> candidates = SearchLayer(
    vectorCopy,
    entryPoint,
    _options.EfConstruction,
    layer,
    includeDeletedResults: false);
```

## 8. Add rebuilding

Returning a new index is safer than mutating the existing index while readers may be using it.

First add the result type:

```csharp
public sealed record HnswRebuildResult<T>(
    HnswIndex<T> Index,
    IReadOnlyDictionary<int, int> NodeIdMap);
```

Then add this method to `HnswIndex<T>`:

```csharp
/// <summary>
/// Creates a new index containing only active nodes.
///
/// Node IDs are reassigned because the rebuilt index is dense. The returned
/// mapping translates old node IDs to new node IDs.
/// </summary>
public HnswRebuildResult<T> Rebuild(
    int? randomSeed = null)
{
    ThrowIfDisposed();

    List<RebuildItem> activeItems;

    _lock.EnterReadLock();

    try
    {
        activeItems =
            new List<RebuildItem>(_activeCount);

        for (int i = 0;
             i < _nodes.Count;
             i++)
        {
            Node node = _nodes[i];

            if (node.IsDeleted)
            {
                continue;
            }

            activeItems.Add(
                new RebuildItem(
                    node.Id,
                    node.Value,
                    (float[])node.Vector.Clone()));
        }
    }
    finally
    {
        _lock.ExitReadLock();
    }

    var rebuiltOptions = _options with
    {
        RandomSeed =
            randomSeed ?? _options.RandomSeed
    };

    var rebuilt = new HnswIndex<T>(
        _dimensions,
        _distanceMetric,
        rebuiltOptions);

    var nodeIdMap =
        new Dictionary<int, int>(
            activeItems.Count);

    try
    {
        foreach (RebuildItem item in activeItems)
        {
            int newNodeId = rebuilt.Add(
                item.Value,
                item.Vector);

            nodeIdMap.Add(
                item.OldNodeId,
                newNodeId);
        }

        return new HnswRebuildResult<T>(
            rebuilt,
            nodeIdMap);
    }
    catch
    {
        rebuilt.Dispose();
        throw;
    }
}

private readonly record struct RebuildItem(
    int OldNodeId,
    T Value,
    float[] Vector);
```

### Why rebuild from vectors instead of copying edges?

Copying existing edges would preserve graph degradation and stale topology. Reinserting active vectors builds a new graph without tombstones and recalculates neighbor relationships.

## 9. Optional rebuild policy

Add:

```csharp
public bool ShouldRebuild(
    double deletedRatioThreshold = 0.20,
    int minimumDeletedNodes = 1_000)
{
    ThrowIfDisposed();

    if (deletedRatioThreshold is <= 0 or > 1)
    {
        throw new ArgumentOutOfRangeException(
            nameof(deletedRatioThreshold));
    }

    ArgumentOutOfRangeException.ThrowIfNegative(
        minimumDeletedNodes);

    _lock.EnterReadLock();

    try
    {
        if (_deletedCount < minimumDeletedNodes ||
            _nodes.Count == 0)
        {
            return false;
        }

        return (double)_deletedCount / _nodes.Count
            >= deletedRatioThreshold;
    }
    finally
    {
        _lock.ExitReadLock();
    }
}
```

Usage:

```csharp
if (index.ShouldRebuild(
        deletedRatioThreshold: 0.20,
        minimumDeletedNodes: 10_000))
{
    HnswRebuildResult<MyDocument> result =
        index.Rebuild();

    HnswIndex<MyDocument> compactedIndex =
        result.Index;

    IReadOnlyDictionary<int, int> changedIds =
        result.NodeIdMap;
}
```

## 10. Update persistence to version 2

Change:

```csharp
private const uint PersistenceVersion = 1;
```

to:

```csharp
private const uint PersistenceVersion = 2;
private const uint MinimumSupportedPersistenceVersion = 1;
```

### Write the deletion flag

In `Save`, write `IsDeleted` after the node level:

```csharp
writer.WriteInt32(node.Id);
writer.WriteInt32(node.Level);
writer.WriteBoolean(node.IsDeleted);
```

Add to `HnswBinaryWriter`:

```csharp
public void WriteBoolean(bool value)
{
    Span<byte> buffer = stackalloc byte[1];
    buffer[0] = value ? (byte)1 : (byte)0;
    WriteBytes(buffer);
}
```

### Load versions 1 and 2

Replace the version check with:

```csharp
uint version = reader.ReadUInt32();

if (version < MinimumSupportedPersistenceVersion ||
    version > PersistenceVersion)
{
    throw new NotSupportedException(
        $"HNSW persistence version {version} is not supported. " +
        $"Supported versions are " +
        $"{MinimumSupportedPersistenceVersion} through " +
        $"{PersistenceVersion}.");
}
```

While reading a node:

```csharp
int nodeId = reader.ReadInt32();

if (nodeId != expectedNodeId)
{
    throw new InvalidDataException(
        $"Expected node identifier {expectedNodeId}, " +
        $"but found {nodeId}.");
}

int level = reader.ReadInt32();

bool isDeleted = version >= 2 &&
    reader.ReadBoolean();
```

Construct the node using:

```csharp
var node = new Node(
    nodeId,
    value,
    vector,
    level,
    isDeleted);
```

After adding it:

```csharp
index._nodes.Add(node);

if (isDeleted)
{
    index._deletedCount++;
}
else
{
    index._activeCount++;
}
```

Add to `HnswBinaryReader`:

```csharp
public bool ReadBoolean()
{
    Span<byte> buffer = stackalloc byte[1];
    ReadExactlyAndHash(buffer);

    return buffer[0] switch
    {
        0 => false,
        1 => true,
        _ => throw new InvalidDataException(
            $"Invalid Boolean value: {buffer[0]}.")
    };
}
```

Version 1 files contain no deletion flag, so all version 1 nodes are treated as active.

## 11. Updated version 2 layout

```text
8 bytes   Magic: "HNSWIDX\0"
UInt32    Format version: 2
UInt32    Feature flags
String    Distance metric persistent ID

Int32     Dimensions
Int32     M
Int32     EfConstruction
Int32     DefaultEfSearch
Int32     MaximumLevel
Int32     RandomSeed
UInt64    PRNG state

Int32     Entry-point node ID
Int32     Maximum graph level
Int32     Node count

Repeated node records:
    Int32     Node ID
    Int32     Node level
    Boolean   IsDeleted

    Int32     Encoded value byte length
    Byte[]    Encoded value

    Int32     Vector dimension count
    Single[]  Vector components

    Int32     Layer count
    Repeated layer records:
        Int32   Neighbor count
        Int32[] Neighbor node IDs

UInt32    CRC-32
```

## Example

```csharp
using var index = new HnswIndex<string>(
    dimensions: 3,
    distanceMetric: new CosineDistance());

int redId = index.Add(
    "red",
    [1.0f, 0.0f, 0.0f]);

int orangeId = index.Add(
    "orange",
    [0.9f, 0.2f, 0.0f]);

int greenId = index.Add(
    "green",
    [0.0f, 1.0f, 0.0f]);

index.Delete(orangeId);

// Searches can traverse orange, but cannot return it.
var results = index.Search(
    [1.0f, 0.1f, 0.0f],
    k: 2);

Console.WriteLine(index.Count);        // 3
Console.WriteLine(index.ActiveCount);  // 2
Console.WriteLine(index.DeletedCount); // 1

HnswRebuildResult<string> rebuild =
    index.Rebuild();

using HnswIndex<string> compacted =
    rebuild.Index;

Console.WriteLine(compacted.Count);        // 2
Console.WriteLine(compacted.DeletedCount); // 0

int newRedId = rebuild.NodeIdMap[redId];
int newGreenId = rebuild.NodeIdMap[greenId];

// orangeId is absent from NodeIdMap.
```

One important consequence is that **node IDs change during rebuilding**. External systems should either apply `NodeIdMap` after each rebuild or use stable application identifiers stored in `T` rather than treating the internal HNSW node ID as a permanent document ID.