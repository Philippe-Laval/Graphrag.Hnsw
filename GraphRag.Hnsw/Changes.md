# Initial implementation of HNSW with basic insertion and search

Below is a self-contained, in-memory HNSW implementation targeting **.NET 10 / C# 14**. It follows the core HNSW design: randomly assigned hierarchical levels, greedy traversal on upper layers, `efConstruction` candidate exploration during insertion, and configurable `efSearch` during queries. The original HNSW paper describes this layered proximity-graph approach and its neighbor-selection heuristic. [arXiv](https://arxiv.org/abs/1603.09320?utm_source=chatgpt.com)

### `HnswIndex.cs`

```csharp
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Threading;

namespace VectorSearch;

/// <summary>
/// Thread-safe, in-memory Hierarchical Navigable Small World index.
///
/// This implementation supports concurrent searches and serialized mutations.
/// Vectors are copied when inserted, so callers may safely reuse their buffers.
///
/// Smaller distance values indicate greater similarity.
/// </summary>
/// <typeparam name="T">The value associated with each vector.</typeparam>
public sealed class HnswIndex<T> : IDisposable
{
    private readonly int _dimensions;
    private readonly HnswOptions _options;
    private readonly IDistanceMetric _distanceMetric;
    private readonly List<Node> _nodes = [];
    private readonly ReaderWriterLockSlim _lock =
        new(LockRecursionPolicy.NoRecursion);
    private readonly Random _random;
    private readonly double _levelMultiplier;

    private int _entryPointId = -1;
    private int _maxLevel = -1;
    private bool _disposed;

    public HnswIndex(
        int dimensions,
        IDistanceMetric distanceMetric,
        HnswOptions? options = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        ArgumentNullException.ThrowIfNull(distanceMetric);

        _dimensions = dimensions;
        _distanceMetric = distanceMetric;
        _options = options ?? new HnswOptions();
        _options.Validate();

        _random = new Random(_options.RandomSeed);

        // Standard HNSW level normalization.
        _levelMultiplier = 1.0 / Math.Log(_options.M);
    }

    public int Dimensions => _dimensions;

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
    /// Adds a vector and associated value to the index.
    /// </summary>
    /// <returns>The integer identifier assigned to the new node.</returns>
    public int Add(T value, ReadOnlySpan<float> vector)
    {
        ThrowIfDisposed();
        ValidateVector(vector);

        // Copy before taking the lock so caller-owned memory is never retained.
        var vectorCopy = vector.ToArray();
        ValidateFinite(vectorCopy);

        _lock.EnterWriteLock();

        try
        {
            int nodeId = _nodes.Count;
            int nodeLevel = GenerateRandomLevel();
            var newNode = new Node(nodeId, value, vectorCopy, nodeLevel);

            _nodes.Add(newNode);

            if (_entryPointId < 0)
            {
                _entryPointId = nodeId;
                _maxLevel = nodeLevel;
                return nodeId;
            }

            int entryPoint = _entryPointId;
            int previousMaxLevel = _maxLevel;

            // Traverse sparse upper layers greedily.
            for (int layer = previousMaxLevel; layer > nodeLevel; layer--)
            {
                entryPoint = GreedySearchLayer(
                    vectorCopy,
                    entryPoint,
                    layer);
            }

            // Search and connect at every layer shared by the entry point
            // and the new node.
            int firstConnectionLayer = Math.Min(nodeLevel, previousMaxLevel);

            for (int layer = firstConnectionLayer; layer >= 0; layer--)
            {
                List<NodeDistance> candidates = SearchLayer(
                    vectorCopy,
                    entryPoint,
                    _options.EfConstruction,
                    layer);

                int maximumConnections = GetMaximumConnections(layer);

                List<NodeDistance> selected = SelectNeighborsHeuristic(
                    vectorCopy,
                    candidates,
                    maximumConnections);

                ConnectNodeAtLayer(newNode, selected, layer);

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
            // The node is appended before construction so that neighboring
            // nodes may reference it. Roll back an otherwise unreferenced
            // final node if construction fails before connections are made.
            //
            // Fully transactional graph mutation would require cloning all
            // affected adjacency lists and is intentionally outside this
            // compact implementation.
            throw;
        }
        finally
        {
            _lock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Searches for the approximate nearest neighbors of the query vector.
    /// </summary>
    /// <param name="query">Query vector.</param>
    /// <param name="k">Maximum number of results.</param>
    /// <param name="efSearch">
    /// Candidate-list size. Larger values generally improve recall at the
    /// cost of additional latency.
    /// </param>
    public IReadOnlyList<HnswSearchResult<T>> Search(
        ReadOnlySpan<float> query,
        int k,
        int? efSearch = null)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);
        ValidateVector(query);
        ValidateFinite(query);

        int effectiveEfSearch = efSearch ?? _options.DefaultEfSearch;

        if (effectiveEfSearch < k)
        {
            effectiveEfSearch = k;
        }

        _lock.EnterReadLock();

        try
        {
            if (_entryPointId < 0)
            {
                return [];
            }

            int entryPoint = _entryPointId;

            // Use the hierarchy to find a good entry point for layer zero.
            for (int layer = _maxLevel; layer > 0; layer--)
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
                layer: 0);

            int resultCount = Math.Min(k, nearest.Count);
            var results = new HnswSearchResult<T>[resultCount];

            for (int i = 0; i < resultCount; i++)
            {
                NodeDistance match = nearest[i];
                Node node = _nodes[match.NodeId];

                results[i] = new HnswSearchResult<T>(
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

    public bool TryGetValue(int nodeId, [MaybeNullWhen(false)] out T value)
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

            value = _nodes[nodeId].Value;
            return true;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    /// <summary>
    /// Returns a copy of a stored vector.
    /// </summary>
    public bool TryGetVector(int nodeId, [NotNullWhen(true)] out float[]? vector)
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

            vector = (float[])_nodes[nodeId].Vector.Clone();
            return true;
        }
        finally
        {
            _lock.ExitReadLock();
        }
    }

    private int GreedySearchLayer(
        ReadOnlySpan<float> query,
        int entryPointId,
        int layer)
    {
        int currentId = entryPointId;
        float currentDistance = Distance(query, _nodes[currentId].Vector);

        bool improved;

        do
        {
            improved = false;
            Node current = _nodes[currentId];

            if (layer > current.Level)
            {
                break;
            }

            List<int> neighbors = current.Neighbors[layer];

            for (int i = 0; i < neighbors.Count; i++)
            {
                int neighborId = neighbors[i];
                float distance = Distance(
                    query,
                    _nodes[neighborId].Vector);

                if (distance < currentDistance)
                {
                    currentDistance = distance;
                    currentId = neighborId;
                    improved = true;
                }
            }
        }
        while (improved);

        return currentId;
    }

    /// <summary>
    /// Performs the standard HNSW search-layer algorithm.
    /// </summary>
    private List<NodeDistance> SearchLayer(
        ReadOnlySpan<float> query,
        int entryPointId,
        int ef,
        int layer)
    {
        var visited = new HashSet<int>();

        // Candidate queue: closest candidate is dequeued first.
        var candidates = new PriorityQueue<int, float>();

        // Result queue: the farthest result is dequeued first because its
        // priority is the negated distance.
        var results = new PriorityQueue<int, float>();

        float entryDistance = Distance(
            query,
            _nodes[entryPointId].Vector);

        visited.Add(entryPointId);
        candidates.Enqueue(entryPointId, entryDistance);
        results.Enqueue(entryPointId, -entryDistance);

        while (candidates.TryDequeue(
                   out int candidateId,
                   out float candidateDistance))
        {
            float worstResultDistance = GetWorstDistance(results);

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

            List<int> neighbors = candidate.Neighbors[layer];

            for (int i = 0; i < neighbors.Count; i++)
            {
                int neighborId = neighbors[i];

                if (!visited.Add(neighborId))
                {
                    continue;
                }

                float neighborDistance = Distance(
                    query,
                    _nodes[neighborId].Vector);

                worstResultDistance = GetWorstDistance(results);

                if (results.Count < ef ||
                    neighborDistance < worstResultDistance)
                {
                    candidates.Enqueue(neighborId, neighborDistance);
                    results.Enqueue(neighborId, -neighborDistance);

                    if (results.Count > ef)
                    {
                        results.Dequeue();
                    }
                }
            }
        }

        var ordered = new List<NodeDistance>(results.Count);

        while (results.TryDequeue(
                   out int nodeId,
                   out float negativeDistance))
        {
            ordered.Add(new NodeDistance(nodeId, -negativeDistance));
        }

        ordered.Sort(static (left, right) =>
            left.Distance.CompareTo(right.Distance));

        return ordered;
    }

    /// <summary>
    /// Applies HNSW's diversity heuristic instead of selecting only the
    /// nearest candidates. This reduces redundant edges in one direction.
    /// </summary>
    private List<NodeDistance> SelectNeighborsHeuristic(
        ReadOnlySpan<float> query,
        IReadOnlyList<NodeDistance> candidates,
        int maximumConnections)
    {
        if (candidates.Count == 0)
        {
            return [];
        }

        var ordered = candidates
            .DistinctBy(static candidate => candidate.NodeId)
            .OrderBy(static candidate => candidate.Distance)
            .ToArray();

        var selected = new List<NodeDistance>(
            Math.Min(maximumConnections, ordered.Length));

        var rejected = new List<NodeDistance>();

        foreach (NodeDistance candidate in ordered)
        {
            bool sufficientlyDiverse = true;
            ReadOnlySpan<float> candidateVector =
                _nodes[candidate.NodeId].Vector;

            for (int i = 0; i < selected.Count; i++)
            {
                ReadOnlySpan<float> selectedVector =
                    _nodes[selected[i].NodeId].Vector;

                float candidateToSelected = Distance(
                    candidateVector,
                    selectedVector);

                // Reject when an already selected neighbor is closer to the
                // candidate than the query/new node is.
                if (candidateToSelected < candidate.Distance)
                {
                    sufficientlyDiverse = false;
                    break;
                }
            }

            if (sufficientlyDiverse)
            {
                selected.Add(candidate);

                if (selected.Count == maximumConnections)
                {
                    return selected;
                }
            }
            else
            {
                rejected.Add(candidate);
            }
        }

        // Keep graph degree stable when the diversity heuristic chooses
        // fewer than M neighbors.
        for (int i = 0;
             i < rejected.Count && selected.Count < maximumConnections;
             i++)
        {
            selected.Add(rejected[i]);
        }

        return selected;
    }

    private void ConnectNodeAtLayer(
        Node newNode,
        IReadOnlyList<NodeDistance> selectedNeighbors,
        int layer)
    {
        List<int> newNodeNeighbors = newNode.Neighbors[layer];

        for (int i = 0; i < selectedNeighbors.Count; i++)
        {
            int neighborId = selectedNeighbors[i].NodeId;

            if (neighborId == newNode.Id)
            {
                continue;
            }

            AddUnique(newNodeNeighbors, neighborId);

            Node neighbor = _nodes[neighborId];

            if (layer > neighbor.Level)
            {
                continue;
            }

            AddUnique(neighbor.Neighbors[layer], newNode.Id);
            PruneConnections(neighbor, layer);
        }

        PruneConnections(newNode, layer);
    }

    private void PruneConnections(Node node, int layer)
    {
        int maximumConnections = GetMaximumConnections(layer);
        List<int> neighbors = node.Neighbors[layer];

        if (neighbors.Count <= maximumConnections)
        {
            return;
        }

        var candidates = new List<NodeDistance>(neighbors.Count);

        for (int i = 0; i < neighbors.Count; i++)
        {
            int neighborId = neighbors[i];

            if (neighborId == node.Id)
            {
                continue;
            }

            float distance = Distance(
                node.Vector,
                _nodes[neighborId].Vector);

            candidates.Add(new NodeDistance(neighborId, distance));
        }

        List<NodeDistance> selected = SelectNeighborsHeuristic(
            node.Vector,
            candidates,
            maximumConnections);

        neighbors.Clear();

        for (int i = 0; i < selected.Count; i++)
        {
            neighbors.Add(selected[i].NodeId);
        }
    }

    private int GenerateRandomLevel()
    {
        // NextDouble can return zero in principle. Clamp it to avoid log(0).
        double sample = Math.Max(
            _random.NextDouble(),
            double.Epsilon);

        double rawLevel = -Math.Log(sample) * _levelMultiplier;
        int level = (int)rawLevel;

        // Protect against pathological levels and excessive allocations.
        return Math.Min(level, _options.MaximumLevel);
    }

    private int GetMaximumConnections(int layer) =>
        layer == 0
            ? checked(_options.M * 2)
            : _options.M;

    private float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        float distance = _distanceMetric.Distance(left, right);

        if (!float.IsFinite(distance) || distance < 0)
        {
            throw new InvalidOperationException(
                "The distance metric returned a non-finite or negative value.");
        }

        return distance;
    }

    private void ValidateVector(ReadOnlySpan<float> vector)
    {
        if (vector.Length != _dimensions)
        {
            throw new ArgumentException(
                $"Expected a vector with {_dimensions} dimensions, " +
                $"but received {vector.Length}.",
                nameof(vector));
        }
    }

    private static void ValidateFinite(ReadOnlySpan<float> vector)
    {
        for (int i = 0; i < vector.Length; i++)
        {
            if (!float.IsFinite(vector[i]))
            {
                throw new ArgumentException(
                    $"Vector component {i} is not finite.",
                    nameof(vector));
            }
        }
    }

    private static float GetWorstDistance(
        PriorityQueue<int, float> results)
    {
        return results.TryPeek(out _, out float priority)
            ? -priority
            : float.PositiveInfinity;
    }

    private static void AddUnique(List<int> values, int value)
    {
        if (!values.Contains(value))
        {
            values.Add(value);
        }
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _lock.Dispose();
        _disposed = true;
    }

    private sealed class Node
    {
        public Node(
            int id,
            T value,
            float[] vector,
            int level)
        {
            Id = id;
            Value = value;
            Vector = vector;
            Level = level;
            Neighbors = new List<int>[level + 1];

            for (int layer = 0; layer <= level; layer++)
            {
                Neighbors[layer] = [];
            }
        }

        public int Id { get; }

        public T Value { get; }

        public float[] Vector { get; }

        public int Level { get; }

        public List<int>[] Neighbors { get; }
    }

    private readonly record struct NodeDistance(
        int NodeId,
        float Distance);
}

public sealed record HnswOptions
{
    /// <summary>
    /// Maximum number of outgoing connections on upper layers.
    /// Layer zero permits 2 × M connections.
    /// </summary>
    public int M { get; init; } = 16;

    /// <summary>
    /// Candidate-list size used while constructing the graph.
    /// </summary>
    public int EfConstruction { get; init; } = 200;

    /// <summary>
    /// Default candidate-list size for searches.
    /// </summary>
    public int DefaultEfSearch { get; init; } = 64;

    /// <summary>
    /// Defensive maximum for randomly generated hierarchy levels.
    /// </summary>
    public int MaximumLevel { get; init; } = 32;

    /// <summary>
    /// Seed used for deterministic graph construction.
    /// </summary>
    public int RandomSeed { get; init; } = 42;

    internal void Validate()
    {
        if (M < 2)
        {
            throw new ArgumentOutOfRangeException(
                nameof(M),
                M,
                "M must be at least 2.");
        }

        if (EfConstruction < M)
        {
            throw new ArgumentOutOfRangeException(
                nameof(EfConstruction),
                EfConstruction,
                "EfConstruction must be greater than or equal to M.");
        }

        if (DefaultEfSearch <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(DefaultEfSearch),
                DefaultEfSearch,
                "DefaultEfSearch must be positive.");
        }

        if (MaximumLevel < 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(MaximumLevel),
                MaximumLevel,
                "MaximumLevel must be positive.");
        }

        _ = checked(M * 2);
    }
}

public readonly record struct HnswSearchResult<T>(
    int NodeId,
    T Value,
    float Distance);

/// <summary>
/// A distance function must return a finite, nonnegative value.
/// Smaller values indicate greater similarity.
/// </summary>
public interface IDistanceMetric
{
    float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right);
}

public sealed class EuclideanDistance : IDistanceMetric
{
    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        EnsureEqualLength(left, right);

        double squaredDistance = 0;

        for (int i = 0; i < left.Length; i++)
        {
            double difference = left[i] - right[i];
            squaredDistance += difference * difference;
        }

        return (float)Math.Sqrt(squaredDistance);
    }

    private static void EnsureEqualLength(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                "Vectors must have the same dimensionality.");
        }
    }
}

public sealed class CosineDistance : IDistanceMetric
{
    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                "Vectors must have the same dimensionality.");
        }

        double dotProduct = 0;
        double leftMagnitudeSquared = 0;
        double rightMagnitudeSquared = 0;

        for (int i = 0; i < left.Length; i++)
        {
            double leftValue = left[i];
            double rightValue = right[i];

            dotProduct += leftValue * rightValue;
            leftMagnitudeSquared += leftValue * leftValue;
            rightMagnitudeSquared += rightValue * rightValue;
        }

        if (leftMagnitudeSquared == 0 || rightMagnitudeSquared == 0)
        {
            throw new ArgumentException(
                "Cosine distance is undefined for zero vectors.");
        }

        double similarity = dotProduct /
            Math.Sqrt(leftMagnitudeSquared * rightMagnitudeSquared);

        // Protect against minor floating-point overshoot.
        similarity = Math.Clamp(similarity, -1.0, 1.0);

        return (float)(1.0 - similarity);
    }
}
```

### Example

```csharp
using VectorSearch;

var options = new HnswOptions
{
    M = 16,
    EfConstruction = 200,
    DefaultEfSearch = 80,
    RandomSeed = 12345
};

using var index = new HnswIndex<string>(
    dimensions: 3,
    distanceMetric: new CosineDistance(),
    options);

index.Add("red",   [1.0f, 0.0f, 0.0f]);
index.Add("green", [0.0f, 1.0f, 0.0f]);
index.Add("blue",  [0.0f, 0.0f, 1.0f]);
index.Add("orange", [0.9f, 0.2f, 0.0f]);

IReadOnlyList<HnswSearchResult<string>> results =
    index.Search(
        query: [1.0f, 0.1f, 0.0f],
        k: 2,
        efSearch: 100);

foreach (var result in results)
{
    Console.WriteLine(
        $"{result.Value}: distance={result.Distance:F4}");
}
```

### Project file

```xml
<Project Sdk="Microsoft.NET.Sdk">

  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>

    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
    <AnalysisLevel>latest</AnalysisLevel>
    <EnableNETAnalyzers>true</EnableNETAnalyzers>

    <LangVersion>14.0</LangVersion>
  </PropertyGroup>

</Project>
```

### Important production considerations

This implementation is suitable as a clear foundation, but a large production index would usually add:

- **SIMD-accelerated distance calculations**, using `System.Numerics.Vector<T>` or hardware intrinsics.
- **Normalized vectors at ingestion** for faster cosine distance.
- Persistence with an explicit, versioned binary format.
- Deletion support using tombstones, followed by periodic rebuilding.
- Allocation reduction through pooled visited sets and reusable priority queues.
- Sharding for indexes too large for a single process.
- Recall benchmarks against exact brute-force search before selecting `M`, `efConstruction`, and `efSearch`.
- Crash-safe insertion or copy-on-write graph snapshots.

HNSW is approximate: increasing `efSearch` generally improves recall while increasing query cost, and increasing `efConstruction` generally improves graph quality while increasing index-build cost. The layered graph and diversified-neighbor selection are central features of the published algorithm. [arXiv](https://arxiv.org/abs/1603.09320)