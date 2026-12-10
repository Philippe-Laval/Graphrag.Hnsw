using GraphRag.Hnsw4.Interfaces;
using GraphRag.Hnsw4.VectorPreprocessors;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Text;
using System.Threading;

namespace GraphRag.Hnsw4;


/// <summary>
/// Thread-safe, in-memory Hierarchical Navigable Small World index.
///
/// This implementation supports concurrent searches and serialized mutations.
/// Vectors are copied when inserted, so callers may safely reuse their buffers.
///
/// Smaller distance values indicate greater similarity.
/// </summary>
/// <typeparam name="T">The value associated with each vector.</typeparam>
public sealed partial class HnswIndex<T> : IDisposable
{
    private readonly int _dimensions;
    private readonly HnswOptions _options;
    private readonly IDistanceMetric _distanceMetric;
    private readonly List<Node> _nodes = [];
    private readonly ReaderWriterLockSlim _lock = new(LockRecursionPolicy.NoRecursion);
    private ulong _randomState;
    private readonly IVectorPreprocessor _vectorPreprocessor;
    private readonly double _levelMultiplier;

    private int _entryPointId = -1;
    private int _maxLevel = -1;
    private bool _disposed;

    private static ReadOnlySpan<byte> PersistenceMagic =>
                                        [
                                            (byte)'H',
                                            (byte)'N',
                                            (byte)'S',
                                            (byte)'W',
                                            (byte)'I',
                                            (byte)'D',
                                            (byte)'X',
                                            0
                                        ];

    private const uint PersistenceVersion = 3;
    private const uint MinimumSupportedPersistenceVersion = 1;
    private const uint PersistenceFlags = 0;

    /// <summary>
    /// The highest-impact combination for typical embedding indexes is:
    /// new NormalizedCosineDistance(), UnitLengthVectorPreprocessor.Instance
    /// That reduces every cosine - distance evaluation to a SIMD dot product plus a subtraction.
    /// 
    /// The preprocessor must match after loading. 
    /// Persist its stable identifier alongside the distance metric, particularly for normalized cosine vectors.
    /// </summary>
    /// <param name="dimensions"></param>
    /// <param name="distanceMetric"></param>
    /// <param name="options"></param>
    /// <param name="vectorPreprocessor"></param>
    public HnswIndex(
        int dimensions,
        IDistanceMetric distanceMetric,
        HnswOptions? options = null,
        IVectorPreprocessor? vectorPreprocessor = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        ArgumentNullException.ThrowIfNull(distanceMetric);

        _dimensions = dimensions;
        _distanceMetric = distanceMetric;
        _options = options ?? new HnswOptions();
        _options.Validate();

        _vectorPreprocessor = vectorPreprocessor ?? NoOpVectorPreprocessor.Instance;

        _randomState = CreateInitialRandomState(_options.RandomSeed);

        // Standard HNSW level normalization.
        _levelMultiplier = 1.0 / Math.Log(_options.M);
    }

    public int Dimensions => _dimensions;



    /// <summary>
    /// Adds a vector and associated value to the index.
    /// </summary>
    /// <returns>The integer identifier assigned to the new node.</returns>
    public int Add(T value, ReadOnlySpan<float> vector)
    {
        ThrowIfDisposed();
        ValidateVector(vector);

        var vectorCopy = vector.ToArray();
        ValidateFinite(vectorCopy);

        // Preprocess the vector copy before acquiring the write lock to avoid holding
        // the lock during potentially expensive operations.
        _vectorPreprocessor.Process(vectorCopy);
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
            // increment the active count immediately after adding the new node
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
            // Because insertion currently mutates the graph after appending the node, also make the count rollback-safe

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

        // Queries must be processed in the same way, but they should not mutate caller memory.
        float[] preparedQuery = query.ToArray();

        _vectorPreprocessor.Process(preparedQuery);
        ValidateFinite(preparedQuery);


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
                    preparedQuery,
                    entryPoint,
                    layer);
            }

            List<NodeDistance> nearest = SearchLayer(
                preparedQuery,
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

    /// <summary>
    /// Make value retrieval tombstone-aware
    /// </summary>
    /// <param name="nodeId"></param>
    /// <param name="value"></param>
    /// <param name="includeDeleted"></param>
    /// <returns></returns>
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

    /// <summary>
    /// Returns a copy of a stored vector.
    /// </summary>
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
    /// Deleted nodes must remain in the candidate queue for navigation, 
    /// but they normally must not occupy result slots.
    /// This version intentionally adds deleted nodes to candidates, but not to results.
    /// </summary>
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
        double sample = Math.Max(
            NextRandomDouble(),
            double.Epsilon);

        double rawLevel = -Math.Log(sample) * _levelMultiplier;
        int level = (int)rawLevel;

        return Math.Min(level, _options.MaximumLevel);
    }

    private double NextRandomDouble()
    {
        // SplitMix64. Small, deterministic, and its complete state can be
        // persisted in a single UInt64.
        ulong value = NextRandomUInt64();

        // Use the upper 53 bits to produce a value in [0, 1).
        return (value >> 11) * (1.0 / (1UL << 53));
    }

    private ulong NextRandomUInt64()
    {
        ulong value = unchecked(
            _randomState += 0x9E3779B97F4A7C15UL);

        value = (value ^ (value >> 30)) *
            0xBF58476D1CE4E5B9UL;

        value = (value ^ (value >> 27)) *
            0x94D049BB133111EBUL;

        return value ^ (value >> 31);
    }

    private static ulong CreateInitialRandomState(int seed)
    {
        ulong state = unchecked(
            (ulong)(long)seed ^ 0xD1B54A32D192ED03UL);

        // Avoid retaining an obvious all-zero state.
        return state == 0
            ? 0xA0761D6478BD642FUL
            : state;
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
        /// <summary>
        /// 
        /// </summary>
        /// <param name="id"></param>
        /// <param name="value"></param>
        /// <param name="vector"></param>
        /// <param name="level"></param>
        /// <param name="isDeleted"></param>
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

        public T Value { get; set; }

        public float[] Vector { get; }

        public int Level { get; }

        public List<int>[] Neighbors { get; }

        public bool IsDeleted { get; set; }
    }

    private readonly record struct NodeDistance(
        int NodeId,
        float Distance);
}

