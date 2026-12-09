# Improvement "Allocation reduction through pooled visited sets and reusable priority queues"

This improvement targets the temporary objects created during every HNSW search.

The original `SearchLayer` allocates:

```csharp
new HashSet<int>();
new PriorityQueue<int, float>();
new PriorityQueue<int, float>();
new List<NodeDistance>();
```

A large index can execute thousands of searches per second. These short-lived allocations increase garbage-collection activity and latency.

A pooled workspace replaces them with reusable objects:

- A generation-stamped `int[]` replaces `HashSet<int>`.
- Candidate and result priority queues are cleared and reused.
- The ordered-result list is cleared and reused.
- A thread-safe pool provides one workspace per concurrent operation.

The workspaces are not shared while in use, so concurrent searches remain safe.

## 1. Add the namespace

```csharp
using System.Collections.Concurrent;
using System.Threading;
```

## 2. Add workspace-pool fields

Add these fields to `HnswIndex<T>`:

```csharp
private readonly ConcurrentBag<SearchWorkspace> _searchWorkspacePool = [];

private readonly int _maximumPooledSearchWorkspaces =
    Math.Max(4, Environment.ProcessorCount * 2);

private int _pooledSearchWorkspaceCount;
```

The pool is bounded so an unusual burst of concurrent requests does not permanently retain a large number of workspaces.

## 3. Add the reusable search workspace

Add this nested class inside `HnswIndex<T>`:

```csharp
private sealed class SearchWorkspace
{
    private int[] _visitGenerations = [];
    private int _currentGeneration;

    public PriorityQueue<int, float> Candidates { get; } = new();

    public PriorityQueue<int, float> Results { get; } = new();

    public List<NodeDistance> OrderedResults { get; } = [];

    public void BeginSearch(int requiredNodeCapacity)
    {
        EnsureCapacity(requiredNodeCapacity);

        Candidates.Clear();
        Results.Clear();
        OrderedResults.Clear();

        if (_currentGeneration == int.MaxValue)
        {
            // Generation values cannot be reused until all old marks
            // have been removed.
            Array.Clear(_visitGenerations);
            _currentGeneration = 1;
        }
        else
        {
            _currentGeneration++;
        }
    }

    public bool TryVisit(int nodeId)
    {
        if ((uint)nodeId >= (uint)_visitGenerations.Length)
        {
            throw new ArgumentOutOfRangeException(
                nameof(nodeId),
                nodeId,
                "The workspace is not large enough for this node.");
        }

        if (_visitGenerations[nodeId] == _currentGeneration)
        {
            return false;
        }

        _visitGenerations[nodeId] = _currentGeneration;
        return true;
    }

    public void ResetForPool()
    {
        Candidates.Clear();
        Results.Clear();
        OrderedResults.Clear();
    }

    private void EnsureCapacity(int requiredCapacity)
    {
        if (requiredCapacity <= _visitGenerations.Length)
        {
            return;
        }

        int newCapacity = _visitGenerations.Length == 0
            ? 256
            : _visitGenerations.Length;

        while (newCapacity < requiredCapacity)
        {
            int doubled;

            try
            {
                doubled = checked(newCapacity * 2);
            }
            catch (OverflowException)
            {
                newCapacity = requiredCapacity;
                break;
            }

            newCapacity = Math.Max(doubled, requiredCapacity);
        }

        Array.Resize(
            ref _visitGenerations,
            newCapacity);
    }
}
```

### How the generation array works

Instead of clearing a Boolean array for every search:

```text
Node 0: visited in generation 31
Node 1: visited in generation 29
Node 2: visited in generation 31
```

When the current search generation is `31`, nodes `0` and `2` are considered visited. Starting another search increments the generation to `32`, making all previous marks logically disappear without clearing the array.

That makes reset effectively constant-time.

## 4. Add workspace rental methods

Add these methods to `HnswIndex<T>`:

```csharp
private SearchWorkspace RentSearchWorkspace(
    int requiredNodeCapacity)
{
    SearchWorkspace workspace;

    if (_searchWorkspacePool.TryTake(out workspace!))
    {
        Interlocked.Decrement(
            ref _pooledSearchWorkspaceCount);
    }
    else
    {
        workspace = new SearchWorkspace();
    }

    workspace.BeginSearch(requiredNodeCapacity);
    return workspace;
}

private void ReturnSearchWorkspace(
    SearchWorkspace workspace)
{
    ArgumentNullException.ThrowIfNull(workspace);

    workspace.ResetForPool();

    int retainedCount = Interlocked.Increment(
        ref _pooledSearchWorkspaceCount);

    if (retainedCount <= _maximumPooledSearchWorkspaces)
    {
        _searchWorkspacePool.Add(workspace);
        return;
    }

    // The pool is full. Let this extra workspace be collected.
    Interlocked.Decrement(
        ref _pooledSearchWorkspaceCount);
}
```

## 5. Replace `SearchLayer`

Change `SearchLayer` so it receives a rented workspace instead of allocating its own collections:

```csharp
private List<NodeDistance> SearchLayer(
    ReadOnlySpan<float> query,
    int entryPointId,
    int ef,
    int layer,
    bool includeDeletedResults,
    SearchWorkspace workspace)
{
    ArgumentNullException.ThrowIfNull(workspace);

    workspace.BeginSearch(_nodes.Count);

    PriorityQueue<int, float> candidates =
        workspace.Candidates;

    PriorityQueue<int, float> results =
        workspace.Results;

    List<NodeDistance> ordered =
        workspace.OrderedResults;

    float entryDistance = Distance(
        query,
        _nodes[entryPointId].Vector);

    workspace.TryVisit(entryPointId);

    candidates.Enqueue(
        entryPointId,
        entryDistance);

    Node entryNode = _nodes[entryPointId];

    if (includeDeletedResults ||
        !entryNode.IsDeleted)
    {
        // Negative priority makes the farthest result appear first.
        results.Enqueue(
            entryPointId,
            -entryDistance);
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

            if (!workspace.TryVisit(neighborId))
            {
                continue;
            }

            Node neighbor = _nodes[neighborId];

            float neighborDistance = Distance(
                query,
                neighbor.Vector);

            // Deleted nodes remain traversable because they may still
            // connect otherwise distant parts of the graph.
            candidates.Enqueue(
                neighborId,
                neighborDistance);

            bool mayBeReturned =
                includeDeletedResults ||
                !neighbor.IsDeleted;

            if (!mayBeReturned)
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
    {
        int distanceComparison =
            left.Distance.CompareTo(right.Distance);

        return distanceComparison != 0
            ? distanceComparison
            : left.NodeId.CompareTo(right.NodeId);
    });

    return ordered;
}
```

The returned list belongs to the workspace. It is valid only until:

- `SearchLayer` is called again with the same workspace, or
- the workspace is returned to the pool.

Therefore, callers must consume or copy the results before either event.

## 6. Update `Search`

Rent one workspace for the complete search:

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

    float[] preparedQuery = query.ToArray();

    _vectorPreprocessor.Process(preparedQuery);
    ValidateFinite(preparedQuery);

    int effectiveEfSearch =
        efSearch ?? _options.DefaultEfSearch;

    effectiveEfSearch = Math.Max(
        effectiveEfSearch,
        k);

    _lock.EnterReadLock();

    SearchWorkspace? workspace = null;

    try
    {
        if (_entryPointId < 0 ||
            _activeCount == 0)
        {
            return [];
        }

        workspace = RentSearchWorkspace(
            _nodes.Count);

        int entryPoint = _entryPointId;

        for (int layer = _maxLevel;
             layer > 0;
             layer--)
        {
            entryPoint = GreedySearchLayer(
                preparedQuery,
                entryPoint,
                layer);
        }

        List<NodeDistance> nearest =
            SearchLayer(
                preparedQuery,
                entryPoint,
                effectiveEfSearch,
                layer: 0,
                includeDeletedResults: false,
                workspace);

        int resultCount = Math.Min(
            k,
            nearest.Count);

        var searchResults =
            new HnswSearchResult<T>[resultCount];

        // Copy results before returning the workspace.
        for (int i = 0;
             i < resultCount;
             i++)
        {
            NodeDistance match = nearest[i];
            Node node = _nodes[match.NodeId];

            searchResults[i] =
                new HnswSearchResult<T>(
                    node.Id,
                    node.Value,
                    match.Distance);
        }

        return searchResults;
    }
    finally
    {
        if (workspace is not null)
        {
            ReturnSearchWorkspace(workspace);
        }

        _lock.ExitReadLock();
    }
}
```

The result array still needs to be allocated because it escapes the method and is returned to the caller. The internal temporary collections no longer need to be allocated.

## 7. Update `Add`

Insertion calls `SearchLayer` once for each relevant graph layer. Reuse a single workspace for the whole insertion.

The relevant structure becomes:

```csharp
public int Add(
    T value,
    ReadOnlySpan<float> vector)
{
    ThrowIfDisposed();
    ValidateVector(vector);

    var vectorCopy = vector.ToArray();

    ValidateFinite(vectorCopy);
    _vectorPreprocessor.Process(vectorCopy);
    ValidateFinite(vectorCopy);

    _lock.EnterWriteLock();

    SearchWorkspace? workspace = null;
    Node? newNode = null;

    try
    {
        workspace = RentSearchWorkspace(
            _nodes.Count + 1);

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
            List<NodeDistance> candidates =
                SearchLayer(
                    vectorCopy,
                    entryPoint,
                    _options.EfConstruction,
                    layer,
                    includeDeletedResults: false,
                    workspace);

            int maximumConnections =
                GetMaximumConnections(layer);

            // This method must finish reading candidates before the next
            // SearchLayer call clears the workspace list.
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
                entryPoint =
                    candidates[0].NodeId;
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
        if (newNode is not null &&
            newNode.Id == _nodes.Count - 1 &&
            !HasAnyConnections(newNode))
        {
            _nodes.RemoveAt(
                _nodes.Count - 1);

            _activeCount--;
        }

        throw;
    }
    finally
    {
        if (workspace is not null)
        {
            ReturnSearchWorkspace(workspace);
        }

        _lock.ExitWriteLock();
    }
}
```

## 8. Reduce allocations in neighbor selection

The previous `SelectNeighborsHeuristic` likely uses:

```csharp
candidates
    .DistinctBy(...)
    .OrderBy(...)
    .ToArray();
```

That creates enumerators, a set, and a new array. Since `SearchLayer` already returns unique nodes sorted by distance, those operations are unnecessary.

Replace it with:

```csharp
private List<NodeDistance> SelectNeighborsHeuristic(
    ReadOnlySpan<float> query,
    IReadOnlyList<NodeDistance> candidates,
    int maximumConnections)
{
    if (candidates.Count == 0)
    {
        return [];
    }

    var selected = new List<NodeDistance>(
        Math.Min(
            maximumConnections,
            candidates.Count));

    List<NodeDistance>? rejected = null;

    for (int candidateIndex = 0;
         candidateIndex < candidates.Count;
         candidateIndex++)
    {
        NodeDistance candidate =
            candidates[candidateIndex];

        if (_nodes[candidate.NodeId].IsDeleted)
        {
            continue;
        }

        bool sufficientlyDiverse = true;

        ReadOnlySpan<float> candidateVector =
            _nodes[candidate.NodeId].Vector;

        for (int selectedIndex = 0;
             selectedIndex < selected.Count;
             selectedIndex++)
        {
            ReadOnlySpan<float> selectedVector =
                _nodes[selected[selectedIndex].NodeId].Vector;

            float candidateToSelected = Distance(
                candidateVector,
                selectedVector);

            if (candidateToSelected <
                candidate.Distance)
            {
                sufficientlyDiverse = false;
                break;
            }
        }

        if (sufficientlyDiverse)
        {
            selected.Add(candidate);

            if (selected.Count ==
                maximumConnections)
            {
                return selected;
            }
        }
        else
        {
            rejected ??= new List<NodeDistance>();
            rejected.Add(candidate);
        }
    }

    if (rejected is null)
    {
        return selected;
    }

    for (int i = 0;
         i < rejected.Count &&
         selected.Count < maximumConnections;
         i++)
    {
        selected.Add(rejected[i]);
    }

    return selected;
}
```

This still allocates the returned `selected` list because it is consumed while the search workspace is reused. That can also be pooled, but distance searches usually dominate allocation volume, so pooling the traversal workspace gives most of the benefit with less complexity.

## 9. Clear retained workspaces on disposal

Update `Dispose`:

```csharp
public void Dispose()
{
    if (_disposed)
    {
        return;
    }

    _lock.Dispose();

    while (_searchWorkspacePool.TryTake(out _))
    {
    }

    Volatile.Write(
        ref _pooledSearchWorkspaceCount,
        0);

    _disposed = true;
}
```

## Why the array is faster than `HashSet<int>`

A `HashSet<int>` requires:

- hashing each node ID,
- probing buckets,
- multiple memory accesses,
- capacity growth,
- clearing or reconstructing the table.

Node IDs in this implementation are dense integers from zero through `Count - 1`. That makes an array a better representation:

```csharp
if (visitGeneration[nodeId] != currentGeneration)
{
    visitGeneration[nodeId] = currentGeneration;
    // First visit in this search.
}
```

This is typically faster and more cache-friendly.

## Memory trade-off

Each pooled workspace retains approximately:

```text
node count × 4 bytes
```

for the generation array.

For one million nodes:

```text
1,000,000 × 4 bytes ≈ 3.8 MiB per workspace
```

With 16 retained workspaces, that is around 61 MiB before queue storage. The bounded pool prevents unbounded retention. For extremely large indexes, lower the limit:

```csharp
private readonly int _maximumPooledSearchWorkspaces = 4;
```

The appropriate limit depends on expected query concurrency and available memory.

## Expected allocation behavior

Before pooling, every layer search may allocate four collections. An insertion that searches six layers can create several dozen temporary objects.

After pooling:

- The visited structure is allocated only when a workspace grows.
- Priority queues reuse their backing arrays.
- The ordered-results list reuses its backing array.
- Normal searches allocate mainly their returned result array and prepared query vector.

The next allocation target would be the query-vector copy. That copy is necessary when preprocessing must not modify the caller’s vector, but it can be rented from `ArrayPool<float>` when the preprocessor and distance interfaces are adjusted to accept a temporary span safely.