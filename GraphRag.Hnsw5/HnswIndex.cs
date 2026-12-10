using GraphRag.Hnsw5.Interfaces;
using GraphRag.Hnsw5.VectorPreprocessors;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics.CodeAnalysis;
using System.Text;
using System.Threading;
using static System.Runtime.InteropServices.JavaScript.JSType;

namespace GraphRag.Hnsw5;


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

    private readonly ConcurrentBag<SearchWorkspace> _searchWorkspacePool = [];

    /*
 Memory trade-off
 Each pooled workspace retains approximately: node count × 4 bytes for the generation array.
 For one million nodes:
 1,000,000 × 4 bytes ≈ 3.8 MiB per workspace
 With 16 retained workspaces, that is around 61 MiB before queue storage.
 The bounded pool prevents unbounded retention. 
 For extremely large indexes, lower the limit:
 private readonly int _maximumPooledSearchWorkspaces = 4;
 The appropriate limit depends on expected query concurrency and available memory.
 */

    // The maximum number of search workspaces to pool is based on the number of logical processors.
    // The pool is bounded so an unusual burst of concurrent requests does not permanently retain a large number of workspaces
    private readonly int _maximumPooledSearchWorkspaces = 
        Math.Max(4, Environment.ProcessorCount * 2);
    // private readonly int _maximumPooledSearchWorkspaces = 4;


    private int _pooledSearchWorkspaceCount;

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
    /// 
    /// Rent one workspace for the complete search.
    /// The result array still needs to be allocated because it escapes the method and is returned to the caller.
    /// The internal temporary collections no longer need to be allocated.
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
    /// 
    /// The returned list belongs to the workspace. It is valid only until:
    /// - SearchLayer is called again with the same workspace, or
    /// - the workspace is returned to the pool.
    /// Therefore, callers must consume or copy the results before either event.
    /// </summary>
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

    /// <summary>
    /// Applies HNSW's diversity heuristic instead of selecting only the
    /// nearest candidates. This reduces redundant edges in one direction.
    /// 
    /// This still allocates the returned selected list because it is consumed while the search workspace is reused. 
    /// That can also be pooled, but distance searches usually dominate allocation volume, 
    /// so pooling the traversal workspace gives most of the benefit with less complexity.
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

        while (_searchWorkspacePool.TryTake(out _))
        {
        }

        Volatile.Write(
            ref _pooledSearchWorkspaceCount,
            0);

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

    /// <summary>
    /// Reusable search workspace
    /// 
    /// How the generation array works
    /// Instead of clearing a Boolean array for every search:
    ///
    /// Node 0: visited in generation 31
    /// Node 1: visited in generation 29
    /// Node 2: visited in generation 31
    ///
    /// When the current search generation is 31, nodes 0 and 2 are considered visited.
    /// Starting another search increments the generation to 32, making all previous marks 
    /// logically disappear without clearing the array.
    /// That makes reset effectively constant-time.
    /// </summary>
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
}

