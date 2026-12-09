# Sharding for indexes too large for a single process

## What sharding means for HNSW

A single HNSW index stores all vectors, graph nodes, and connections in one process. Eventually, it may exceed:

- available RAM,
- acceptable rebuild time,
- persistence-file size,
- CPU capacity for searches,
- one process’s reliability requirements.

**Sharding** divides the dataset into several independent HNSW indexes:

```text
Coordinator
 ├─ Shard 0: documents A–F
 ├─ Shard 1: documents G–M
 ├─ Shard 2: documents N–S
 └─ Shard 3: documents T–Z
```

Writes are routed to one shard. Searches use **scatter–gather**:

1. Send the query to every shard.
2. Each shard returns its nearest candidates.
3. Merge the candidates.
4. Return the global top `k`.

```text
Query
  ├──> Shard 0 ──> local top 20
  ├──> Shard 1 ──> local top 20
  ├──> Shard 2 ──> local top 20
  └──> Shard 3 ──> local top 20
                         │
                         ▼
                  merge global top 10
```

The implementation below works in-process but places shards behind an asynchronous interface. That interface can later be implemented using gRPC, HTTP, named pipes, or another transport without changing the coordinator.

---

# 1. Shard-aware identifiers

Internal HNSW node IDs are only unique within one shard. A global identifier therefore contains both the shard and the local node ID.

```csharp
namespace VectorSearch.Sharding;

public readonly record struct ShardedNodeId(
    int ShardIndex,
    int LocalNodeId);
```

A search result also carries the shard-aware identifier:

```csharp
namespace VectorSearch.Sharding;

public readonly record struct ShardedSearchResult<T>(
    ShardedNodeId Id,
    T Value,
    float Distance);
```

---

# 2. Shard abstraction

The coordinator should not depend directly on `HnswIndex<T>`. Instead, define a transport-neutral shard interface.

```csharp
namespace VectorSearch.Sharding;

public interface IHnswShard<T> : IAsyncDisposable
{
    string Name { get; }

    ValueTask<int> AddAsync(
        T value,
        ReadOnlyMemory<float> vector,
        CancellationToken cancellationToken = default);

    ValueTask<bool> DeleteAsync(
        int localNodeId,
        CancellationToken cancellationToken = default);

    ValueTask<bool> RestoreAsync(
        int localNodeId,
        CancellationToken cancellationToken = default);

    ValueTask<IReadOnlyList<HnswSearchResult<T>>> SearchAsync(
        ReadOnlyMemory<float> query,
        int k,
        int? efSearch = null,
        CancellationToken cancellationToken = default);

    ValueTask<int> GetActiveCountAsync(
        CancellationToken cancellationToken = default);

    ValueTask SaveAsync(
        CancellationToken cancellationToken = default);
}
```

Although the current `HnswIndex<T>` is synchronous, asynchronous methods make the interface suitable for remote shards later.

---

# 3. In-process shard implementation

This adapter wraps the existing `HnswIndex<T>`.

```csharp
namespace VectorSearch.Sharding;

public sealed class InProcessHnswShard<T> : IHnswShard<T>
{
    private readonly HnswIndex<T> _index;
    private readonly string? _persistencePath;
    private readonly IHnswValueCodec<T>? _valueCodec;

    private bool _disposed;

    public InProcessHnswShard(
        string name,
        HnswIndex<T> index,
        string? persistencePath = null,
        IHnswValueCodec<T>? valueCodec = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(index);

        if ((persistencePath is null) != (valueCodec is null))
        {
            throw new ArgumentException(
                "Persistence path and value codec must either both be " +
                "provided or both be omitted.");
        }

        Name = name;
        _index = index;
        _persistencePath = persistencePath;
        _valueCodec = valueCodec;
    }

    public string Name { get; }

    public ValueTask<int> AddAsync(
        T value,
        ReadOnlyMemory<float> vector,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();

        int nodeId = _index.Add(
            value,
            vector.Span);

        return ValueTask.FromResult(nodeId);
    }

    public ValueTask<bool> DeleteAsync(
        int localNodeId,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();

        return ValueTask.FromResult(
            _index.Delete(localNodeId));
    }

    public ValueTask<bool> RestoreAsync(
        int localNodeId,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();

        return ValueTask.FromResult(
            _index.Restore(localNodeId));
    }

    public ValueTask<IReadOnlyList<HnswSearchResult<T>>> SearchAsync(
        ReadOnlyMemory<float> query,
        int k,
        int? efSearch = null,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();

        IReadOnlyList<HnswSearchResult<T>> results =
            _index.Search(
                query.Span,
                k,
                efSearch);

        return ValueTask.FromResult(results);
    }

    public ValueTask<int> GetActiveCountAsync(
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();

        return ValueTask.FromResult(
            _index.ActiveCount);
    }

    public ValueTask SaveAsync(
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();

        if (_persistencePath is null ||
            _valueCodec is null)
        {
            return ValueTask.CompletedTask;
        }

        _index.Save(
            _persistencePath,
            _valueCodec);

        return ValueTask.CompletedTask;
    }

    public ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return ValueTask.CompletedTask;
        }

        _index.Dispose();
        _disposed = true;

        return ValueTask.CompletedTask;
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(
            _disposed,
            this);
    }
}
```

For large local indexes, file I/O can be moved to `Task.Run`, but doing so is not automatically beneficial. It consumes a thread-pool thread rather than making synchronous file I/O genuinely asynchronous.

---

# 4. Stable write routing

Writes need a deterministic shard-selection strategy.

Do not use:

```csharp
routingKey.GetHashCode()
```

String hash codes may be randomized between processes. Use an explicit stable hash.

```csharp
namespace VectorSearch.Sharding;

public interface IShardRouter
{
    int SelectShard(
        string routingKey,
        int shardCount);
}
```

A stable FNV-1a implementation:

```csharp
namespace VectorSearch.Sharding;

public sealed class StableHashShardRouter : IShardRouter
{
    private const ulong OffsetBasis =
        14695981039346656037UL;

    private const ulong Prime =
        1099511628211UL;

    public int SelectShard(
        string routingKey,
        int shardCount)
    {
        ArgumentNullException.ThrowIfNull(routingKey);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            shardCount);

        ulong hash = OffsetBasis;

        // Hash both bytes of each UTF-16 character explicitly.
        // This is deterministic across processes and runtime versions.
        foreach (char character in routingKey)
        {
            hash ^= (byte)character;
            hash *= Prime;

            hash ^= (byte)(character >> 8);
            hash *= Prime;
        }

        return (int)(hash % (uint)shardCount);
    }
}
```

A routing key should generally be a stable application identifier:

```text
customer-123/document-456
product-987
tenant-42/article-88
```

Using a tenant or customer prefix can also improve data locality.

---

# 5. Search failure handling

When shards run in separate processes, one may be temporarily unavailable. Define whether a search should fail completely or return partial results.

```csharp
namespace VectorSearch.Sharding;

public enum ShardFailureMode
{
    FailFast,
    ReturnPartialResults
}
```

Search responses can report failed shards:

```csharp
namespace VectorSearch.Sharding;

public sealed record ShardedSearchResponse<T>(
    IReadOnlyList<ShardedSearchResult<T>> Results,
    IReadOnlyList<string> FailedShards)
{
    public bool IsPartial => FailedShards.Count > 0;
}
```

---

# 6. Sharded HNSW coordinator

```csharp
using System.Collections.ObjectModel;

namespace VectorSearch.Sharding;

public sealed class ShardedHnswIndex<T> : IAsyncDisposable
{
    private readonly IReadOnlyList<IHnswShard<T>> _shards;
    private readonly IShardRouter _router;
    private readonly SemaphoreSlim _searchConcurrency;

    private readonly int _shardOversamplingFactor;
    private readonly ShardFailureMode _failureMode;

    private bool _disposed;

    public ShardedHnswIndex(
        IEnumerable<IHnswShard<T>> shards,
        IShardRouter? router = null,
        int? maximumConcurrentShardSearches = null,
        int shardOversamplingFactor = 2,
        ShardFailureMode failureMode =
            ShardFailureMode.FailFast)
    {
        ArgumentNullException.ThrowIfNull(shards);

        IHnswShard<T>[] shardArray =
            shards.ToArray();

        if (shardArray.Length == 0)
        {
            throw new ArgumentException(
                "At least one shard is required.",
                nameof(shards));
        }

        if (shardArray.Any(static shard => shard is null))
        {
            throw new ArgumentException(
                "The shard collection must not contain null values.",
                nameof(shards));
        }

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            shardOversamplingFactor);

        int concurrency =
            maximumConcurrentShardSearches ??
            Math.Min(
                shardArray.Length,
                Math.Max(1, Environment.ProcessorCount));

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            concurrency);

        _shards = Array.AsReadOnly(shardArray);
        _router = router ?? new StableHashShardRouter();
        _searchConcurrency = new SemaphoreSlim(
            concurrency,
            concurrency);

        _shardOversamplingFactor =
            shardOversamplingFactor;

        _failureMode = failureMode;
    }

    public int ShardCount => _shards.Count;

    public IReadOnlyList<string> ShardNames =>
        new ReadOnlyCollection<string>(
            _shards
                .Select(static shard => shard.Name)
                .ToArray());

    public async ValueTask<ShardedNodeId> AddAsync(
        string routingKey,
        T value,
        ReadOnlyMemory<float> vector,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(
            routingKey);

        cancellationToken.ThrowIfCancellationRequested();

        int shardIndex = _router.SelectShard(
            routingKey,
            _shards.Count);

        IHnswShard<T> shard =
            _shards[shardIndex];

        int localNodeId = await shard.AddAsync(
            value,
            vector,
            cancellationToken);

        return new ShardedNodeId(
            shardIndex,
            localNodeId);
    }

    public async ValueTask<bool> DeleteAsync(
        ShardedNodeId nodeId,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        IHnswShard<T> shard =
            GetShard(nodeId.ShardIndex);

        return await shard.DeleteAsync(
            nodeId.LocalNodeId,
            cancellationToken);
    }

    public async ValueTask<bool> RestoreAsync(
        ShardedNodeId nodeId,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        IHnswShard<T> shard =
            GetShard(nodeId.ShardIndex);

        return await shard.RestoreAsync(
            nodeId.LocalNodeId,
            cancellationToken);
    }

    public async ValueTask<ShardedSearchResponse<T>> SearchAsync(
        ReadOnlyMemory<float> query,
        int k,
        int? efSearch = null,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

        cancellationToken.ThrowIfCancellationRequested();

        // Copy once because caller-owned memory must remain valid while
        // all asynchronous shard operations are in progress.
        float[] queryCopy = query.ToArray();

        int localK;

        try
        {
            localK = checked(
                k * _shardOversamplingFactor);
        }
        catch (OverflowException)
        {
            localK = int.MaxValue;
        }

        var tasks =
            new Task<ShardSearchOutcome<T>>[_shards.Count];

        for (int shardIndex = 0;
             shardIndex < _shards.Count;
             shardIndex++)
        {
            tasks[shardIndex] = SearchShardAsync(
                shardIndex,
                queryCopy,
                localK,
                efSearch,
                cancellationToken);
        }

        ShardSearchOutcome<T>[] outcomes;

        try
        {
            outcomes = await Task.WhenAll(tasks);
        }
        catch when (
            _failureMode ==
            ShardFailureMode.ReturnPartialResults)
        {
            // SearchShardAsync captures ordinary shard failures in partial
            // mode. This catch mainly preserves cancellation semantics.
            cancellationToken.ThrowIfCancellationRequested();
            throw;
        }

        var failedShards = new List<string>();

        // Keep only the global k best results.
        // Negative priorities make the farthest retained result appear first.
        var topResults =
            new PriorityQueue<
                ShardedSearchResult<T>,
                float>();

        foreach (ShardSearchOutcome<T> outcome in outcomes)
        {
            if (outcome.Exception is not null)
            {
                failedShards.Add(
                    _shards[outcome.ShardIndex].Name);

                continue;
            }

            IReadOnlyList<HnswSearchResult<T>> shardResults =
                outcome.Results!;

            foreach (HnswSearchResult<T> localResult
                     in shardResults)
            {
                var globalResult =
                    new ShardedSearchResult<T>(
                        new ShardedNodeId(
                            outcome.ShardIndex,
                            localResult.NodeId),
                        localResult.Value,
                        localResult.Distance);

                AddToGlobalTopK(
                    topResults,
                    globalResult,
                    k);
            }
        }

        var orderedResults =
            new List<ShardedSearchResult<T>>(
                topResults.Count);

        while (topResults.TryDequeue(
                   out ShardedSearchResult<T> result,
                   out _))
        {
            orderedResults.Add(result);
        }

        orderedResults.Sort(
            static (left, right) =>
            {
                int distanceComparison =
                    left.Distance.CompareTo(
                        right.Distance);

                if (distanceComparison != 0)
                {
                    return distanceComparison;
                }

                int shardComparison =
                    left.Id.ShardIndex.CompareTo(
                        right.Id.ShardIndex);

                return shardComparison != 0
                    ? shardComparison
                    : left.Id.LocalNodeId.CompareTo(
                        right.Id.LocalNodeId);
            });

        return new ShardedSearchResponse<T>(
            orderedResults,
            failedShards);
    }

    public async ValueTask<long> GetActiveCountAsync(
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        var tasks = new Task<int>[_shards.Count];

        for (int i = 0; i < _shards.Count; i++)
        {
            tasks[i] = _shards[i]
                .GetActiveCountAsync(cancellationToken)
                .AsTask();
        }

        int[] counts = await Task.WhenAll(tasks);

        long total = 0;

        foreach (int count in counts)
        {
            total = checked(total + count);
        }

        return total;
    }

    public async ValueTask SaveAllAsync(
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        var tasks =
            new Task[_shards.Count];

        for (int i = 0; i < _shards.Count; i++)
        {
            tasks[i] = SaveShardAsync(
                _shards[i],
                cancellationToken);
        }

        await Task.WhenAll(tasks);
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        List<Exception>? exceptions = null;

        foreach (IHnswShard<T> shard in _shards)
        {
            try
            {
                await shard.DisposeAsync();
            }
            catch (Exception exception)
            {
                exceptions ??= [];
                exceptions.Add(exception);
            }
        }

        _searchConcurrency.Dispose();

        if (exceptions is not null)
        {
            throw new AggregateException(
                "One or more shards failed during disposal.",
                exceptions);
        }
    }

    private async Task<ShardSearchOutcome<T>> SearchShardAsync(
        int shardIndex,
        ReadOnlyMemory<float> query,
        int k,
        int? efSearch,
        CancellationToken cancellationToken)
    {
        await _searchConcurrency.WaitAsync(
            cancellationToken);

        try
        {
            IReadOnlyList<HnswSearchResult<T>> results =
                await _shards[shardIndex].SearchAsync(
                    query,
                    k,
                    efSearch,
                    cancellationToken);

            return ShardSearchOutcome<T>.Succeeded(
                shardIndex,
                results);
        }
        catch (OperationCanceledException)
            when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception exception)
        {
            if (_failureMode ==
                ShardFailureMode.FailFast)
            {
                throw new HnswShardException(
                    _shards[shardIndex].Name,
                    exception);
            }

            return ShardSearchOutcome<T>.Failed(
                shardIndex,
                exception);
        }
        finally
        {
            _searchConcurrency.Release();
        }
    }

    private static void AddToGlobalTopK(
        PriorityQueue<ShardedSearchResult<T>, float> queue,
        ShardedSearchResult<T> candidate,
        int k)
    {
        if (queue.Count < k)
        {
            queue.Enqueue(
                candidate,
                -candidate.Distance);

            return;
        }

        queue.TryPeek(
            out _,
            out float worstPriority);

        float worstDistance =
            -worstPriority;

        if (candidate.Distance >= worstDistance)
        {
            return;
        }

        queue.Dequeue();

        queue.Enqueue(
            candidate,
            -candidate.Distance);
    }

    private static async Task SaveShardAsync(
        IHnswShard<T> shard,
        CancellationToken cancellationToken)
    {
        await shard.SaveAsync(
            cancellationToken);
    }

    private IHnswShard<T> GetShard(int shardIndex)
    {
        if ((uint)shardIndex >=
            (uint)_shards.Count)
        {
            throw new ArgumentOutOfRangeException(
                nameof(shardIndex),
                shardIndex,
                "The shard does not exist.");
        }

        return _shards[shardIndex];
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(
            _disposed,
            this);
    }

    private sealed record ShardSearchOutcome<TValue>(
        int ShardIndex,
        IReadOnlyList<HnswSearchResult<TValue>>? Results,
        Exception? Exception)
    {
        public static ShardSearchOutcome<TValue> Succeeded(
            int shardIndex,
            IReadOnlyList<HnswSearchResult<TValue>> results)
        {
            return new ShardSearchOutcome<TValue>(
                shardIndex,
                results,
                null);
        }

        public static ShardSearchOutcome<TValue> Failed(
            int shardIndex,
            Exception exception)
        {
            return new ShardSearchOutcome<TValue>(
                shardIndex,
                null,
                exception);
        }
    }
}
```

Add the shard exception type:

```csharp
namespace VectorSearch.Sharding;

public sealed class HnswShardException : Exception
{
    public HnswShardException(
        string shardName,
        Exception innerException)
        : base(
            $"HNSW shard '{shardName}' failed.",
            innerException)
    {
        ShardName = shardName;
    }

    public string ShardName { get; }
}
```

---

# 7. Creating local shards

```csharp
using VectorSearch;
using VectorSearch.Sharding;

const int dimensions = 768;
const int shardCount = 4;

var shards = new List<IHnswShard<MyDocument>>();

for (int i = 0; i < shardCount; i++)
{
    var index = new HnswIndex<MyDocument>(
        dimensions,
        new NormalizedCosineDistance(),
        new HnswOptions
        {
            M = 16,
            EfConstruction = 200,
            DefaultEfSearch = 100,
            RandomSeed = 10_000 + i
        },
        UnitLengthVectorPreprocessor.Instance);

    shards.Add(
        new InProcessHnswShard<MyDocument>(
            name: $"shard-{i}",
            index,
            persistencePath: $"data/shard-{i}.hnsw",
            valueCodec: myDocumentCodec));
}

await using var shardedIndex =
    new ShardedHnswIndex<MyDocument>(
        shards,
        router: new StableHashShardRouter(),
        maximumConcurrentShardSearches: 4,
        shardOversamplingFactor: 2,
        failureMode:
            ShardFailureMode.ReturnPartialResults);
```

Example value type:

```csharp
public sealed record MyDocument(
    string DocumentId,
    string Title);
```

---

# 8. Adding documents

```csharp
float[] embedding = GetEmbedding();

var document = new MyDocument(
    DocumentId: "document-123",
    Title: "Understanding vector search");

ShardedNodeId nodeId =
    await shardedIndex.AddAsync(
        routingKey: document.DocumentId,
        value: document,
        vector: embedding);

Console.WriteLine(
    $"Stored in shard {nodeId.ShardIndex}, " +
    $"local node {nodeId.LocalNodeId}.");
```

Persist the returned `ShardedNodeId` alongside the application document so later deletion does not need to recompute its location.

---

# 9. Searching all shards

```csharp
float[] queryEmbedding = GetQueryEmbedding();

ShardedSearchResponse<MyDocument> response =
    await shardedIndex.SearchAsync(
        queryEmbedding,
        k: 10,
        efSearch: 150);

foreach (ShardedSearchResult<MyDocument> result
         in response.Results)
{
    Console.WriteLine(
        $"{result.Value.Title} " +
        $"distance={result.Distance:F4} " +
        $"shard={result.Id.ShardIndex}");
}

if (response.IsPartial)
{
    Console.WriteLine(
        "Some shards failed: " +
        string.Join(", ", response.FailedShards));
}
```

---

# 10. Deleting a sharded node

```csharp
bool deleted =
    await shardedIndex.DeleteAsync(nodeId);
```

The shard identifier is necessary because local node ID `42` may exist independently in every shard.

---

# 11. Loading persisted shards

Each shard has its own persistence file:

```text
data/
 ├─ shard-0.hnsw
 ├─ shard-1.hnsw
 ├─ shard-2.hnsw
 └─ shard-3.hnsw
```

```csharp
var loadedShards =
    new List<IHnswShard<MyDocument>>();

for (int i = 0; i < shardCount; i++)
{
    string path = $"data/shard-{i}.hnsw";

    HnswIndex<MyDocument> index =
        File.Exists(path)
            ? HnswIndex<MyDocument>.Load(
                path,
                new NormalizedCosineDistance(),
                UnitLengthVectorPreprocessor.Instance,
                myDocumentCodec)
            : new HnswIndex<MyDocument>(
                dimensions,
                new NormalizedCosineDistance(),
                new HnswOptions
                {
                    RandomSeed = 10_000 + i
                },
                UnitLengthVectorPreprocessor.Instance);

    loadedShards.Add(
        new InProcessHnswShard<MyDocument>(
            $"shard-{i}",
            index,
            path,
            myDocumentCodec));
}
```

---

## Why oversample per shard?

Suppose the caller requests ten results:

```csharp
k: 10
```

Each shard could return ten candidates. Because HNSW is approximate, however, asking each shard for more candidates may improve the final merged recall:

```csharp
shardOversamplingFactor: 2
```

Each shard then returns up to twenty candidates, after which the coordinator chooses the global ten.

Oversampling improves recall at the cost of:

- more work on each shard,
- larger network responses for remote shards,
- more merge work.

Values between `1` and `4` are common starting points for benchmarking.

## Partitioning strategies

The code uses stable hash partitioning, which usually distributes documents evenly. Other strategies are possible:

**Tenant routing:** store all vectors for one customer on the same shard. This makes tenant-filtered queries efficient but can create uneven shard sizes.

**Semantic partitioning:** cluster vectors and assign each cluster to a shard. Searches can contact only likely clusters, but routing and rebalancing become much more complicated.

**Random or round-robin partitioning:** simple and balanced, but updates require retaining the assigned shard ID.

**Replication:** store each shard on multiple processes for availability. One replica handles writes, while multiple replicas may serve searches.

Stable hashing plus scatter–gather is generally the simplest correct starting point.

## Important limitation

This implementation distributes data, but a query still contacts every shard. Therefore:

- total storage scales horizontally,
- query CPU scales horizontally,
- coordinator merge cost stays small,
- network traffic grows with shard count,
- latency is influenced by the slowest contacted shard.

At very large shard counts, the next improvement is usually **two-stage routing**: first identify the most relevant shards, then query only those shards. That requires semantic shard centroids or another routing index.

# myDocumentCodec codec with `JsonValueCodec<MyDocument>`

Use `JsonValueCodec<MyDocument>` with a source-generated `JsonTypeInfo<MyDocument>`. This avoids reflection-based JSON serialization and works well with trimming and Native AOT.

## 1. Define the document type

```csharp
public sealed record MyDocument(
    string DocumentId,
    string Title);
```

## 2. Define the JSON source-generation context

Create a file such as `ApplicationJsonContext.cs`:

```csharp
using System.Text.Json.Serialization;

[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    WriteIndented = false)]
[JsonSerializable(typeof(MyDocument))]
internal partial class ApplicationJsonContext : JsonSerializerContext
{
}
```

The compiler generates `ApplicationJsonContext.Default.MyDocument`, which is the `JsonTypeInfo<MyDocument>` required by the codec.

## 3. Use the `JsonValueCodec<T>` implementation

```csharp
using System.Text.Json.Serialization.Metadata;
using System.Text.Json;

public sealed class JsonValueCodec<T> : IHnswValueCodec<T>
{
    private readonly JsonTypeInfo<T> _typeInfo;

    public JsonValueCodec(JsonTypeInfo<T> typeInfo)
    {
        ArgumentNullException.ThrowIfNull(typeInfo);
        _typeInfo = typeInfo;
    }

    public byte[] Encode(T value)
    {
        return JsonSerializer.SerializeToUtf8Bytes(
            value,
            _typeInfo);
    }

    public T Decode(ReadOnlySpan<byte> data)
    {
        return JsonSerializer.Deserialize(
            data,
            _typeInfo)
            ?? throw new InvalidDataException(
                $"The persisted {typeof(T).Name} value " +
                "deserialized to null.");
    }
}
```

## 4. Create `myDocumentCodec`

```csharp
IHnswValueCodec<MyDocument> myDocumentCodec =
    new JsonValueCodec<MyDocument>(
        ApplicationJsonContext.Default.MyDocument);
```

You can now use that variable in the shard initialization code.

## 5. Complete shard initialization

```csharp
using VectorSearch;
using VectorSearch.Sharding;

const int dimensions = 768;
const int shardCount = 4;

IHnswValueCodec<MyDocument> myDocumentCodec =
    new JsonValueCodec<MyDocument>(
        ApplicationJsonContext.Default.MyDocument);

var shards = new List<IHnswShard<MyDocument>>();

for (int shardIndex = 0;
     shardIndex < shardCount;
     shardIndex++)
{
    var index = new HnswIndex<MyDocument>(
        dimensions,
        new NormalizedCosineDistance(),
        new HnswOptions
        {
            M = 16,
            EfConstruction = 200,
            DefaultEfSearch = 100,
            RandomSeed = 10_000 + shardIndex
        },
        UnitLengthVectorPreprocessor.Instance);

    shards.Add(
        new InProcessHnswShard<MyDocument>(
            name: $"shard-{shardIndex}",
            index: index,
            persistencePath:
                $"data/shard-{shardIndex}.hnsw",
            valueCodec: myDocumentCodec));
}

await using var shardedIndex =
    new ShardedHnswIndex<MyDocument>(
        shards,
        router: new StableHashShardRouter(),
        maximumConcurrentShardSearches: 4,
        shardOversamplingFactor: 2,
        failureMode:
            ShardFailureMode.ReturnPartialResults);
```

## 6. Adding and saving documents

```csharp
var document = new MyDocument(
    DocumentId: "document-123",
    Title: "Understanding vector search");

float[] embedding = GetEmbedding();

ShardedNodeId nodeId =
    await shardedIndex.AddAsync(
        routingKey: document.DocumentId,
        value: document,
        vector: embedding);

await shardedIndex.SaveAllAsync();
```

Each `MyDocument` value is encoded as UTF-8 JSON inside its shard's binary persistence file.

Conceptually, the stored value bytes look like:

```json
{"documentId":"document-123","title":"Understanding vector search"}
```

The outer HNSW file remains your versioned binary format; only each node's `T` value is represented as JSON.

## 7. Loading the persisted shards

Use the same codec when loading:

```csharp
IHnswValueCodec<MyDocument> myDocumentCodec =
    new JsonValueCodec<MyDocument>(
        ApplicationJsonContext.Default.MyDocument);

var loadedShards =
    new List<IHnswShard<MyDocument>>();

for (int shardIndex = 0;
     shardIndex < shardCount;
     shardIndex++)
{
    string path =
        $"data/shard-{shardIndex}.hnsw";

    HnswIndex<MyDocument> index;

    if (File.Exists(path))
    {
        index = HnswIndex<MyDocument>.Load(
            path,
            new NormalizedCosineDistance(),
            UnitLengthVectorPreprocessor.Instance,
            myDocumentCodec);
    }
    else
    {
        index = new HnswIndex<MyDocument>(
            dimensions,
            new NormalizedCosineDistance(),
            new HnswOptions
            {
                M = 16,
                EfConstruction = 200,
                DefaultEfSearch = 100,
                RandomSeed = 10_000 + shardIndex
            },
            UnitLengthVectorPreprocessor.Instance);
    }

    loadedShards.Add(
        new InProcessHnswShard<MyDocument>(
            name: $"shard-{shardIndex}",
            index: index,
            persistencePath: path,
            valueCodec: myDocumentCodec));
}

await using var shardedIndex =
    new ShardedHnswIndex<MyDocument>(
        loadedShards,
        router: new StableHashShardRouter(),
        maximumConcurrentShardSearches: 4,
        shardOversamplingFactor: 2,
        failureMode:
            ShardFailureMode.ReturnPartialResults);
```

## JSON schema compatibility

Your HNSW format has its own version number, but the JSON representation of `MyDocument` also forms part of the persisted contract.

Adding an optional property is generally straightforward:

```csharp
public sealed record MyDocument(
    string DocumentId,
    string Title,
    string? Category = null);
```

Renaming or removing properties can lose data or break deserialization. For persisted values, use explicit JSON property names so C# refactoring does not accidentally change the storage schema:

```csharp
using System.Text.Json.Serialization;

public sealed record MyDocument(
    [property: JsonPropertyName("documentId")]
    string DocumentId,

    [property: JsonPropertyName("title")]
    string Title,

    [property: JsonPropertyName("category")]
    string? Category = null);
```

With explicit names, renaming `DocumentId` in C# does not automatically alter the persisted `"documentId"` field.

#  Improvement "Recall benchmarks against exact brute-force search before selecting M, efConstruction, and efSearch"

## What recall benchmarking means

HNSW is approximate. It may return neighbors that are very close without always returning the mathematically closest neighbors.

To measure its accuracy, compare HNSW against an **exact brute-force search**:

1. Compute the distance from each query to every vector.
2. Sort those distances.
3. Take the exact top `k`.
4. Run the same query through HNSW.
5. Measure how many exact neighbors appeared in the HNSW result.

For example:

```text
Exact top 5:  [8, 17, 22, 41, 93]
HNSW top 5:   [8, 17, 22, 55, 93]

Intersection: [8, 17, 22, 93]

Recall@5 = 4 / 5 = 0.80
```

You then test combinations of:

- `M`: graph connectivity and memory usage.
- `EfConstruction`: graph quality and index-build cost.
- `efSearch`: query accuracy and latency.

A typical tuning objective is something like:

> Find the fastest configuration with recall@10 of at least 0.95.

The benchmark below measures:

- mean recall,
- minimum recall,
- median, p95, and p99 query latency,
- index construction time,
- approximate managed-memory growth,
- queries per second.

---

# 1. Benchmark data types

```csharp
namespace VectorSearch.Benchmarks;

public sealed record HnswBenchmarkConfiguration(
    int M,
    int EfConstruction,
    int EfSearch)
{
    public override string ToString() =>
        $"M={M}, efConstruction={EfConstruction}, efSearch={EfSearch}";
}

public sealed record HnswBenchmarkResult(
    HnswBenchmarkConfiguration Configuration,
    int DatasetSize,
    int QueryCount,
    int K,
    double MeanRecall,
    double MinimumRecall,
    double MedianLatencyMilliseconds,
    double P95LatencyMilliseconds,
    double P99LatencyMilliseconds,
    double MeanLatencyMilliseconds,
    double QueriesPerSecond,
    TimeSpan ConstructionTime,
    long ApproximateManagedBytes)
{
    public override string ToString()
    {
        return
            $"{Configuration}, " +
            $"recall={MeanRecall:P2}, " +
            $"minRecall={MinimumRecall:P2}, " +
            $"p50={MedianLatencyMilliseconds:F3} ms, " +
            $"p95={P95LatencyMilliseconds:F3} ms, " +
            $"p99={P99LatencyMilliseconds:F3} ms, " +
            $"QPS={QueriesPerSecond:F1}, " +
            $"build={ConstructionTime.TotalSeconds:F2} s";
    }
}
```

Use a small value stored in the HNSW index so the search result directly identifies the source vector:

```csharp
namespace VectorSearch.Benchmarks;

public readonly record struct BenchmarkDocument(int VectorId);
```

---

# 2. Exact brute-force search

This implementation uses the same metric and preprocessor as the HNSW index. That is important: comparing normalized HNSW vectors against unnormalized brute-force vectors would make the recall measurement invalid.

```csharp
namespace VectorSearch.Benchmarks;

public sealed class ExactVectorIndex
{
    private readonly float[][] _vectors;
    private readonly IDistanceMetric _distanceMetric;
    private readonly IVectorPreprocessor _vectorPreprocessor;
    private readonly int _dimensions;

    public ExactVectorIndex(
        IReadOnlyList<float[]> vectors,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        ArgumentNullException.ThrowIfNull(distanceMetric);
        ArgumentNullException.ThrowIfNull(vectorPreprocessor);

        if (vectors.Count == 0)
        {
            throw new ArgumentException(
                "At least one vector is required.",
                nameof(vectors));
        }

        _dimensions = vectors[0].Length;

        if (_dimensions == 0)
        {
            throw new ArgumentException(
                "Vectors must not be empty.",
                nameof(vectors));
        }

        _distanceMetric = distanceMetric;
        _vectorPreprocessor = vectorPreprocessor;
        _vectors = new float[vectors.Count][];

        for (int i = 0; i < vectors.Count; i++)
        {
            float[] source = vectors[i];

            ArgumentNullException.ThrowIfNull(source);

            if (source.Length != _dimensions)
            {
                throw new ArgumentException(
                    $"Vector {i} has {source.Length} dimensions; " +
                    $"{_dimensions} were expected.",
                    nameof(vectors));
            }

            float[] prepared = source.ToArray();
            ValidateFinite(prepared);

            _vectorPreprocessor.Process(prepared);
            ValidateFinite(prepared);

            _vectors[i] = prepared;
        }
    }

    public int Count => _vectors.Length;

    public IReadOnlyList<ExactSearchResult> Search(
        ReadOnlySpan<float> query,
        int k)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

        if (query.Length != _dimensions)
        {
            throw new ArgumentException(
                $"Expected {_dimensions} dimensions, " +
                $"but received {query.Length}.",
                nameof(query));
        }

        float[] preparedQuery = query.ToArray();

        ValidateFinite(preparedQuery);
        _vectorPreprocessor.Process(preparedQuery);
        ValidateFinite(preparedQuery);

        int resultCount = Math.Min(k, _vectors.Length);

        // Negative distance makes the farthest retained neighbor appear
        // first, allowing it to be removed when a better vector is found.
        var nearest = new PriorityQueue<ExactSearchResult, float>(
            resultCount);

        for (int vectorId = 0;
             vectorId < _vectors.Length;
             vectorId++)
        {
            float distance = _distanceMetric.Distance(
                preparedQuery,
                _vectors[vectorId]);

            var candidate = new ExactSearchResult(
                vectorId,
                distance);

            if (nearest.Count < resultCount)
            {
                nearest.Enqueue(candidate, -distance);
                continue;
            }

            nearest.TryPeek(
                out _,
                out float negativeWorstDistance);

            float worstDistance = -negativeWorstDistance;

            if (distance >= worstDistance)
            {
                continue;
            }

            nearest.Dequeue();
            nearest.Enqueue(candidate, -distance);
        }

        var results =
            new ExactSearchResult[nearest.Count];

        int index = results.Length - 1;

        while (nearest.TryDequeue(
                   out ExactSearchResult result,
                   out _))
        {
            results[index--] = result;
        }

        Array.Sort(
            results,
            static (left, right) =>
            {
                int comparison =
                    left.Distance.CompareTo(right.Distance);

                return comparison != 0
                    ? comparison
                    : left.VectorId.CompareTo(right.VectorId);
            });

        return results;
    }

    private static void ValidateFinite(
        ReadOnlySpan<float> vector)
    {
        for (int i = 0; i < vector.Length; i++)
        {
            if (!float.IsFinite(vector[i]))
            {
                throw new ArgumentException(
                    $"Vector component {i} is not finite.");
            }
        }
    }
}

public readonly record struct ExactSearchResult(
    int VectorId,
    float Distance);
```

Brute-force complexity is `O(N × dimensions)` for every query. That is intentionally expensive because it serves as the ground truth.

---

# 3. Recall calculation

```csharp
namespace VectorSearch.Benchmarks;

public static class RecallCalculator
{
    public static double RecallAtK(
        IReadOnlyList<ExactSearchResult> exactResults,
        IReadOnlyList<HnswSearchResult<BenchmarkDocument>> approximateResults,
        int k)
    {
        ArgumentNullException.ThrowIfNull(exactResults);
        ArgumentNullException.ThrowIfNull(approximateResults);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

        int denominator = Math.Min(k, exactResults.Count);

        if (denominator == 0)
        {
            return 1.0;
        }

        var exactIds = new HashSet<int>();

        for (int i = 0;
             i < denominator;
             i++)
        {
            exactIds.Add(exactResults[i].VectorId);
        }

        int approximateCount =
            Math.Min(k, approximateResults.Count);

        int matches = 0;

        for (int i = 0;
             i < approximateCount;
             i++)
        {
            int vectorId =
                approximateResults[i].Value.VectorId;

            if (exactIds.Contains(vectorId))
            {
                matches++;
            }
        }

        return (double)matches / denominator;
    }
}
```

This calculates standard set-based `Recall@K`. Result ordering within the top `k` does not affect recall.

---

# 4. Ground-truth query set

Exact search is expensive, so compute the exact results once and reuse them across all HNSW configurations.

```csharp
namespace VectorSearch.Benchmarks;

public sealed record BenchmarkQuery(
    float[] Vector,
    IReadOnlyList<ExactSearchResult> ExactResults);

public static class BenchmarkGroundTruth
{
    public static IReadOnlyList<BenchmarkQuery> Create(
        ExactVectorIndex exactIndex,
        IReadOnlyList<float[]> queries,
        int k)
    {
        ArgumentNullException.ThrowIfNull(exactIndex);
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

        var result = new BenchmarkQuery[queries.Count];

        for (int i = 0; i < queries.Count; i++)
        {
            float[] query = queries[i]
                ?? throw new ArgumentException(
                    $"Query {i} is null.",
                    nameof(queries));

            result[i] = new BenchmarkQuery(
                query.ToArray(),
                exactIndex.Search(query, k));
        }

        return result;
    }
}
```

---

# 5. HNSW benchmark runner

```csharp
using System.Diagnostics;

namespace VectorSearch.Benchmarks;

public sealed class HnswRecallBenchmark
{
    private readonly IReadOnlyList<float[]> _dataset;
    private readonly IReadOnlyList<BenchmarkQuery> _queries;
    private readonly IDistanceMetric _distanceMetric;
    private readonly IVectorPreprocessor _vectorPreprocessor;
    private readonly int _dimensions;
    private readonly int _k;
    private readonly int _warmupQueryCount;
    private readonly int _randomSeed;

    public HnswRecallBenchmark(
        IReadOnlyList<float[]> dataset,
        IReadOnlyList<BenchmarkQuery> queries,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        int k,
        int warmupQueryCount = 25,
        int randomSeed = 42)
    {
        ArgumentNullException.ThrowIfNull(dataset);
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(distanceMetric);
        ArgumentNullException.ThrowIfNull(vectorPreprocessor);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);
        ArgumentOutOfRangeException.ThrowIfNegative(warmupQueryCount);

        if (dataset.Count == 0)
        {
            throw new ArgumentException(
                "The dataset must not be empty.",
                nameof(dataset));
        }

        if (queries.Count == 0)
        {
            throw new ArgumentException(
                "At least one query is required.",
                nameof(queries));
        }

        _dimensions = dataset[0].Length;

        if (_dimensions == 0)
        {
            throw new ArgumentException(
                "Vectors must not be empty.",
                nameof(dataset));
        }

        for (int i = 0; i < dataset.Count; i++)
        {
            if (dataset[i].Length != _dimensions)
            {
                throw new ArgumentException(
                    $"Dataset vector {i} has the wrong dimensions.",
                    nameof(dataset));
            }
        }

        _dataset = dataset;
        _queries = queries;
        _distanceMetric = distanceMetric;
        _vectorPreprocessor = vectorPreprocessor;
        _k = k;
        _warmupQueryCount = warmupQueryCount;
        _randomSeed = randomSeed;
    }

    public HnswBenchmarkResult Run(
        HnswBenchmarkConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);

        ValidateConfiguration(configuration);

        ForceFullGarbageCollection();
        long memoryBefore = GC.GetTotalMemory(forceFullCollection: true);

        var constructionStopwatch = Stopwatch.StartNew();

        using var index =
            new HnswIndex<BenchmarkDocument>(
                _dimensions,
                _distanceMetric,
                new HnswOptions
                {
                    M = configuration.M,
                    EfConstruction =
                        configuration.EfConstruction,
                    DefaultEfSearch =
                        configuration.EfSearch,
                    RandomSeed = _randomSeed
                },
                _vectorPreprocessor);

        for (int vectorId = 0;
             vectorId < _dataset.Count;
             vectorId++)
        {
            index.Add(
                new BenchmarkDocument(vectorId),
                _dataset[vectorId]);
        }

        constructionStopwatch.Stop();

        long memoryAfter =
            GC.GetTotalMemory(forceFullCollection: true);

        long approximateManagedBytes =
            Math.Max(0, memoryAfter - memoryBefore);

        WarmUp(index, configuration.EfSearch);

        var recalls =
            new double[_queries.Count];

        var latencies =
            new double[_queries.Count];

        var totalSearchStopwatch =
            Stopwatch.StartNew();

        for (int queryIndex = 0;
             queryIndex < _queries.Count;
             queryIndex++)
        {
            BenchmarkQuery query =
                _queries[queryIndex];

            long started = Stopwatch.GetTimestamp();

            IReadOnlyList<HnswSearchResult<BenchmarkDocument>>
                approximateResults = index.Search(
                    query.Vector,
                    _k,
                    configuration.EfSearch);

            long finished = Stopwatch.GetTimestamp();

            latencies[queryIndex] =
                Stopwatch.GetElapsedTime(
                    started,
                    finished).TotalMilliseconds;

            recalls[queryIndex] =
                RecallCalculator.RecallAtK(
                    query.ExactResults,
                    approximateResults,
                    _k);
        }

        totalSearchStopwatch.Stop();

        Array.Sort(latencies);

        double totalSeconds =
            totalSearchStopwatch.Elapsed.TotalSeconds;

        return new HnswBenchmarkResult(
            configuration,
            DatasetSize: _dataset.Count,
            QueryCount: _queries.Count,
            K: _k,
            MeanRecall: recalls.Average(),
            MinimumRecall: recalls.Min(),
            MedianLatencyMilliseconds:
                Percentile(latencies, 0.50),
            P95LatencyMilliseconds:
                Percentile(latencies, 0.95),
            P99LatencyMilliseconds:
                Percentile(latencies, 0.99),
            MeanLatencyMilliseconds:
                latencies.Average(),
            QueriesPerSecond:
                totalSeconds > 0
                    ? _queries.Count / totalSeconds
                    : double.PositiveInfinity,
            ConstructionTime:
                constructionStopwatch.Elapsed,
            ApproximateManagedBytes:
                approximateManagedBytes);
    }

    public IReadOnlyList<HnswBenchmarkResult> RunAll(
        IEnumerable<HnswBenchmarkConfiguration>
            configurations)
    {
        ArgumentNullException.ThrowIfNull(configurations);

        var results =
            new List<HnswBenchmarkResult>();

        foreach (HnswBenchmarkConfiguration configuration
                 in configurations)
        {
            results.Add(Run(configuration));
        }

        return results;
    }

    private void WarmUp(
        HnswIndex<BenchmarkDocument> index,
        int efSearch)
    {
        int warmupCount = Math.Min(
            _warmupQueryCount,
            _queries.Count);

        for (int i = 0; i < warmupCount; i++)
        {
            _ = index.Search(
                _queries[i].Vector,
                _k,
                efSearch);
        }
    }

    private static void ValidateConfiguration(
        HnswBenchmarkConfiguration configuration)
    {
        if (configuration.M < 2)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "M must be at least 2.");
        }

        if (configuration.EfConstruction <
            configuration.M)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "EfConstruction must be at least M.");
        }

        if (configuration.EfSearch <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "EfSearch must be positive.");
        }
    }

    private static double Percentile(
        IReadOnlyList<double> sortedValues,
        double percentile)
    {
        if (sortedValues.Count == 0)
        {
            return 0;
        }

        if (sortedValues.Count == 1)
        {
            return sortedValues[0];
        }

        double position =
            percentile * (sortedValues.Count - 1);

        int lowerIndex = (int)Math.Floor(position);
        int upperIndex = (int)Math.Ceiling(position);

        if (lowerIndex == upperIndex)
        {
            return sortedValues[lowerIndex];
        }

        double fraction = position - lowerIndex;

        return sortedValues[lowerIndex] +
            ((sortedValues[upperIndex] -
              sortedValues[lowerIndex]) * fraction);
    }

    private static void ForceFullGarbageCollection()
    {
        GC.Collect(
            GC.MaxGeneration,
            GCCollectionMode.Forced,
            blocking: true,
            compacting: true);

        GC.WaitForPendingFinalizers();

        GC.Collect(
            GC.MaxGeneration,
            GCCollectionMode.Forced,
            blocking: true,
            compacting: true);
    }
}
```

The managed-memory value is only an approximation. It is useful for comparing configurations in the same process, but it is not a complete measurement of process working set.

---

# 6. Configuration generator

```csharp
namespace VectorSearch.Benchmarks;

public static class HnswConfigurationGrid
{
    public static IReadOnlyList<HnswBenchmarkConfiguration> Create(
        IEnumerable<int> mValues,
        IEnumerable<int> efConstructionValues,
        IEnumerable<int> efSearchValues)
    {
        ArgumentNullException.ThrowIfNull(mValues);
        ArgumentNullException.ThrowIfNull(
            efConstructionValues);
        ArgumentNullException.ThrowIfNull(efSearchValues);

        int[] ms = mValues.Distinct().Order().ToArray();
        int[] constructions =
            efConstructionValues.Distinct().Order().ToArray();
        int[] searches =
            efSearchValues.Distinct().Order().ToArray();

        var result =
            new List<HnswBenchmarkConfiguration>();

        foreach (int m in ms)
        {
            foreach (int efConstruction in constructions)
            {
                if (efConstruction < m)
                {
                    continue;
                }

                foreach (int efSearch in searches)
                {
                    result.Add(
                        new HnswBenchmarkConfiguration(
                            m,
                            efConstruction,
                            efSearch));
                }
            }
        }

        return result;
    }
}
```

---

# 7. Selecting a configuration

This helper chooses the lowest-latency configuration that meets a target recall.

```csharp
namespace VectorSearch.Benchmarks;

public static class HnswBenchmarkSelection
{
    public static HnswBenchmarkResult? SelectFastest(
        IEnumerable<HnswBenchmarkResult> results,
        double minimumMeanRecall,
        double? minimumWorstCaseRecall = null)
    {
        ArgumentNullException.ThrowIfNull(results);

        if (minimumMeanRecall is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(minimumMeanRecall));
        }

        if (minimumWorstCaseRecall is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(minimumWorstCaseRecall));
        }

        return results
            .Where(result =>
                result.MeanRecall >= minimumMeanRecall)
            .Where(result =>
                minimumWorstCaseRecall is null ||
                result.MinimumRecall >=
                minimumWorstCaseRecall.Value)
            .OrderBy(result =>
                result.P95LatencyMilliseconds)
            .ThenBy(result =>
                result.MeanLatencyMilliseconds)
            .ThenBy(result =>
                result.ApproximateManagedBytes)
            .FirstOrDefault();
    }
}
```

---

# 8. Complete example

```csharp
using VectorSearch;
using VectorSearch.Benchmarks;

const int dimensions = 768;
const int datasetSize = 100_000;
const int queryCount = 1_000;
const int k = 10;

IReadOnlyList<float[]> dataset =
    LoadDatasetVectors();

IReadOnlyList<float[]> queries =
    LoadRepresentativeQueryVectors();

IDistanceMetric distanceMetric =
    new NormalizedCosineDistance();

IVectorPreprocessor vectorPreprocessor =
    UnitLengthVectorPreprocessor.Instance;

Console.WriteLine("Computing exact ground truth...");

var exactIndex = new ExactVectorIndex(
    dataset,
    distanceMetric,
    vectorPreprocessor);

IReadOnlyList<BenchmarkQuery> groundTruth =
    BenchmarkGroundTruth.Create(
        exactIndex,
        queries,
        k);

var benchmark = new HnswRecallBenchmark(
    dataset,
    groundTruth,
    distanceMetric,
    vectorPreprocessor,
    k,
    warmupQueryCount: 50,
    randomSeed: 42);

IReadOnlyList<HnswBenchmarkConfiguration>
    configurations = HnswConfigurationGrid.Create(
        mValues: [8, 16, 24, 32],
        efConstructionValues: [100, 200, 400],
        efSearchValues: [20, 40, 80, 120, 200]);

foreach (HnswBenchmarkConfiguration configuration
         in configurations)
{
    Console.WriteLine(
        $"Testing {configuration}...");

    HnswBenchmarkResult result =
        benchmark.Run(configuration);

    Console.WriteLine(result);
}
```

Store all results:

```csharp
IReadOnlyList<HnswBenchmarkResult> results =
    benchmark.RunAll(configurations);

HnswBenchmarkResult? selected =
    HnswBenchmarkSelection.SelectFastest(
        results,
        minimumMeanRecall: 0.95,
        minimumWorstCaseRecall: 0.80);

if (selected is null)
{
    Console.WriteLine(
        "No configuration met the recall requirement.");
}
else
{
    Console.WriteLine(
        $"Selected: {selected}");
}
```

---

# 9. CSV output

```csharp
using System.Globalization;
using System.Text;

namespace VectorSearch.Benchmarks;

public static class HnswBenchmarkCsv
{
    public static void Write(
        string path,
        IEnumerable<HnswBenchmarkResult> results)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(results);

        using var writer = new StreamWriter(
            path,
            append: false,
            new UTF8Encoding(
                encoderShouldEmitUTF8Identifier: false));

        writer.WriteLine(
            "M,EfConstruction,EfSearch," +
            "DatasetSize,QueryCount,K," +
            "MeanRecall,MinimumRecall," +
            "MeanLatencyMs,P50LatencyMs," +
            "P95LatencyMs,P99LatencyMs," +
            "QueriesPerSecond,ConstructionSeconds," +
            "ApproximateManagedBytes");

        foreach (HnswBenchmarkResult result in results)
        {
            HnswBenchmarkConfiguration configuration =
                result.Configuration;

            writer.WriteLine(
                string.Join(
                    ',',
                    configuration.M,
                    configuration.EfConstruction,
                    configuration.EfSearch,
                    result.DatasetSize,
                    result.QueryCount,
                    result.K,
                    Format(result.MeanRecall),
                    Format(result.MinimumRecall),
                    Format(result.MeanLatencyMilliseconds),
                    Format(result.MedianLatencyMilliseconds),
                    Format(result.P95LatencyMilliseconds),
                    Format(result.P99LatencyMilliseconds),
                    Format(result.QueriesPerSecond),
                    Format(result.ConstructionTime.TotalSeconds),
                    result.ApproximateManagedBytes));
        }
    }

    private static string Format(double value) =>
        value.ToString(
            "G17",
            CultureInfo.InvariantCulture);
}
```

Usage:

```csharp
HnswBenchmarkCsv.Write(
    "hnsw-benchmark.csv",
    results);
```

---

## Interpreting the parameters

### `M`

Higher `M` generally means:

- more edges per node,
- greater memory use,
- slower insertion,
- potentially better recall,
- potentially more distance calculations per search.

Common values to test are:

```csharp
[8, 16, 24, 32, 48]
```

### `EfConstruction`

Higher `EfConstruction` generally means:

- slower index construction,
- better neighbor selection during insertion,
- higher-quality graph,
- potentially better recall at the same `efSearch`.

Common values:

```csharp
[100, 200, 400, 800]
```

### `efSearch`

Higher `efSearch` generally means:

- more candidates evaluated per query,
- higher query latency,
- higher recall,
- no change to persisted graph structure.

Common values:

```csharp
[20, 40, 80, 120, 200, 400]
```

Because `efSearch` does not require rebuilding the index, an optimized benchmark can build once for each `(M, EfConstruction)` pair and test multiple `efSearch` values against that same index.

---

## Important benchmarking practices

Use query vectors representative of actual production traffic. Random synthetic vectors may produce very different recall characteristics.

Keep the exact search and HNSW index consistent:

```text
Same distance metric
Same vector normalization
Same dataset
Same exclusion/filtering rules
Same value of k
```

Run benchmarks in Release mode without a debugger:

```bash
dotnet run -c Release
```

For more reliable latency results, run each configuration in a separate process. This reduces interference from previous configurations, retained memory, JIT state, and garbage collection.

Also consider measuring two forms of accuracy:

- **Recall@K:** whether the correct neighbors were found.
- **Distance ratio:** how far the approximate results are from the exact result distances.

Recall is usually the primary metric for selecting HNSW parameters.

# Improvement : "Crash-safe insertion or copy-on-write graph snapshots."

There are two related problems:

1. **Exception-safe insertion:** an exception during `Add` must not leave the in-memory graph half-modified.
2. **Crash-safe insertion:** a process or machine crash must not leave the persisted index half-written.

A practical solution is **copy-on-write snapshots**:

```text
Current snapshot A
      │
      ├─ readers continue using A
      │
      └─ writer clones A → modifies clone B → persists B
                                             │
                                             └─ atomically publishes B
```

The original snapshot is never mutated. If building or saving the new snapshot fails, the old snapshot remains active. After the new snapshot has been durably written, `Interlocked.Exchange` atomically publishes its reference; `Volatile.Read` gives readers the appropriate memory-ordering guarantees. [Microsoft Learn](https://learn.microsoft.com/en-us/dotnet/api/system.threading.interlocked.exchange?view=net-10.0\&utm_source=chatgpt.com)

The trade-off is significant: cloning an entire HNSW index for every insertion is expensive. This implementation prioritizes correctness and is best used with **batched mutations**.

# `CrashSafeHnswStore<T>`

This wrapper uses the persistence support already added to `HnswIndex<T>`.

```csharp
using System.Threading;

namespace VectorSearch;

/// <summary>
/// Provides copy-on-write, crash-safe publication of HNSW snapshots.
///
/// Readers use immutable published generations. Writers clone the current
/// generation, apply mutations to the clone, persist it, and then atomically
/// publish it.
/// </summary>
public sealed class CrashSafeHnswStore<T> : IAsyncDisposable
{
    private readonly string _snapshotPath;
    private readonly IDistanceMetric _distanceMetric;
    private readonly IVectorPreprocessor _vectorPreprocessor;
    private readonly IHnswValueCodec<T> _valueCodec;
    private readonly HnswLoadLimits? _loadLimits;

    private readonly SemaphoreSlim _writerGate = new(1, 1);

    private SnapshotHolder _current;
    private int _disposed;

    private CrashSafeHnswStore(
        string snapshotPath,
        HnswIndex<T> initialIndex,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        IHnswValueCodec<T> valueCodec,
        HnswLoadLimits? loadLimits)
    {
        _snapshotPath = snapshotPath;
        _distanceMetric = distanceMetric;
        _vectorPreprocessor = vectorPreprocessor;
        _valueCodec = valueCodec;
        _loadLimits = loadLimits;
        _current = new SnapshotHolder(initialIndex);
    }

    public static CrashSafeHnswStore<T> OpenOrCreate(
        string snapshotPath,
        int dimensions,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        IHnswValueCodec<T> valueCodec,
        HnswOptions? options = null,
        HnswLoadLimits? loadLimits = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(snapshotPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        ArgumentNullException.ThrowIfNull(distanceMetric);
        ArgumentNullException.ThrowIfNull(vectorPreprocessor);
        ArgumentNullException.ThrowIfNull(valueCodec);

        string fullPath = Path.GetFullPath(snapshotPath);
        string? directory = Path.GetDirectoryName(fullPath);

        if (string.IsNullOrWhiteSpace(directory))
        {
            throw new ArgumentException(
                "The snapshot path must have a parent directory.",
                nameof(snapshotPath));
        }

        Directory.CreateDirectory(directory);

        HnswIndex<T> index;

        if (File.Exists(fullPath))
        {
            index = HnswIndex<T>.Load(
                fullPath,
                distanceMetric,
                vectorPreprocessor,
                valueCodec,
                loadLimits);
        }
        else
        {
            index = new HnswIndex<T>(
                dimensions,
                distanceMetric,
                options,
                vectorPreprocessor);
        }

        return new CrashSafeHnswStore<T>(
            fullPath,
            index,
            distanceMetric,
            vectorPreprocessor,
            valueCodec,
            loadLimits);
    }

    public int Count
    {
        get
        {
            using SnapshotLease lease = AcquireSnapshot();
            return lease.Index.Count;
        }
    }

    public int ActiveCount
    {
        get
        {
            using SnapshotLease lease = AcquireSnapshot();
            return lease.Index.ActiveCount;
        }
    }

    public IReadOnlyList<HnswSearchResult<T>> Search(
        ReadOnlySpan<float> query,
        int k,
        int? efSearch = null)
    {
        ThrowIfDisposed();

        using SnapshotLease lease = AcquireSnapshot();

        return lease.Index.Search(
            query,
            k,
            efSearch);
    }

    /// <summary>
    /// Adds one value through a complete copy-on-write transaction.
    ///
    /// For high ingestion rates, prefer ApplyBatchAsync.
    /// </summary>
    public async ValueTask<int> AddAsync(
        T value,
        ReadOnlyMemory<float> vector,
        CancellationToken cancellationToken = default)
    {
        int addedNodeId = -1;

        await ApplyMutationAsync(
            index =>
            {
                addedNodeId = index.Add(
                    value,
                    vector.Span);
            },
            cancellationToken);

        return addedNodeId;
    }

    public async ValueTask<bool> DeleteAsync(
        int nodeId,
        CancellationToken cancellationToken = default)
    {
        bool deleted = false;

        await ApplyMutationAsync(
            index =>
            {
                deleted = index.Delete(nodeId);
            },
            cancellationToken);

        return deleted;
    }

    public async ValueTask<bool> RestoreAsync(
        int nodeId,
        CancellationToken cancellationToken = default)
    {
        bool restored = false;

        await ApplyMutationAsync(
            index =>
            {
                restored = index.Restore(nodeId);
            },
            cancellationToken);

        return restored;
    }

    /// <summary>
    /// Applies several mutations to one cloned graph and publishes them
    /// together as a single transaction.
    /// </summary>
    public ValueTask ApplyBatchAsync(
        Action<HnswIndex<T>> mutations,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mutations);

        return ApplyMutationAsync(
            mutations,
            cancellationToken);
    }

    private async ValueTask ApplyMutationAsync(
        Action<HnswIndex<T>> mutation,
        CancellationToken cancellationToken)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(mutation);

        await _writerGate.WaitAsync(cancellationToken);

        HnswIndex<T>? candidate = null;

        try
        {
            ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();

            using SnapshotLease currentLease =
                AcquireSnapshot();

            candidate = CloneIndex(
                currentLease.Index,
                cancellationToken);

            // All graph mutations happen only on the unpublished candidate.
            mutation(candidate);

            cancellationToken.ThrowIfCancellationRequested();

            // The candidate is persisted before it becomes visible to
            // in-memory readers.
            PersistCandidate(
                candidate,
                cancellationToken);

            var newHolder =
                new SnapshotHolder(candidate);

            candidate = null;

            // Publish the fully constructed generation in one atomic step.
            SnapshotHolder previous =
                Interlocked.Exchange(
                    ref _current,
                    newHolder);

            // Existing readers may still hold the previous generation.
            // It is disposed after the final lease is released.
            previous.Retire();
        }
        finally
        {
            candidate?.Dispose();
            _writerGate.Release();
        }
    }

    private HnswIndex<T> CloneIndex(
        HnswIndex<T> source,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        // Reuse the existing explicit binary format to produce an exact
        // graph clone, including levels, edges, tombstones, and PRNG state.
        using var buffer = new MemoryStream();

        source.Save(
            buffer,
            _valueCodec,
            leaveOpen: true);

        cancellationToken.ThrowIfCancellationRequested();

        buffer.Position = 0;

        return HnswIndex<T>.Load(
            buffer,
            _distanceMetric,
            _vectorPreprocessor,
            _valueCodec,
            _loadLimits,
            leaveOpen: true);
    }

    private void PersistCandidate(
        HnswIndex<T> candidate,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        string directory =
            Path.GetDirectoryName(_snapshotPath)
            ?? throw new InvalidOperationException(
                "The snapshot path has no parent directory.");

        string fileName =
            Path.GetFileName(_snapshotPath);

        string temporaryPath = Path.Combine(
            directory,
            $".{fileName}.{Guid.NewGuid():N}.tmp");

        string backupPath = Path.Combine(
            directory,
            $".{fileName}.backup");

        try
        {
            using (var stream = new FileStream(
                       temporaryPath,
                       FileMode.CreateNew,
                       FileAccess.Write,
                       FileShare.None,
                       bufferSize: 1024 * 1024,
                       options: FileOptions.SequentialScan))
            {
                candidate.Save(
                    stream,
                    _valueCodec,
                    leaveOpen: true);

                // Ask the operating system to flush file contents and
                // metadata before publication.
                stream.Flush(flushToDisk: true);
            }

            cancellationToken.ThrowIfCancellationRequested();

            ReplaceSnapshotFile(
                temporaryPath,
                _snapshotPath,
                backupPath);
        }
        finally
        {
            TryDeleteFile(temporaryPath);
        }
    }

    private static void ReplaceSnapshotFile(
        string temporaryPath,
        string destinationPath,
        string backupPath)
    {
        if (!File.Exists(destinationPath))
        {
            // Both paths are in the same directory so this remains on the
            // same filesystem.
            File.Move(
                temporaryPath,
                destinationPath);

            return;
        }

        TryDeleteFile(backupPath);

        try
        {
            File.Replace(
                temporaryPath,
                destinationPath,
                backupPath,
                ignoreMetadataErrors: false);
        }
        catch (PlatformNotSupportedException)
        {
            // Less robust fallback for filesystems/platforms without
            // File.Replace support.
            File.Move(
                temporaryPath,
                destinationPath,
                overwrite: true);
        }
    }

    private SnapshotLease AcquireSnapshot()
    {
        ThrowIfDisposed();

        while (true)
        {
            SnapshotHolder holder =
                Volatile.Read(ref _current);

            if (holder.TryAcquire())
            {
                if (Volatile.Read(ref _disposed) != 0)
                {
                    holder.Release();
                    ThrowIfDisposed();
                }

                return new SnapshotLease(holder);
            }

            // The generation was retired between reading its reference and
            // acquiring its lease. Retry against the newly published one.
            Thread.Yield();
        }
    }

    private static void TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch
        {
            // Cleanup failures should not hide the original operation error.
        }
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(
            Volatile.Read(ref _disposed) != 0,
            this);
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(
                ref _disposed,
                1) != 0)
        {
            return;
        }

        await _writerGate.WaitAsync();

        try
        {
            SnapshotHolder holder =
                Volatile.Read(ref _current);

            holder.Retire();
        }
        finally
        {
            _writerGate.Release();
            _writerGate.Dispose();
        }
    }

    private sealed class SnapshotHolder
    {
        private readonly HnswIndex<T> _index;

        private int _leaseCount;
        private int _retired;
        private int _disposed;

        public SnapshotHolder(HnswIndex<T> index)
        {
            ArgumentNullException.ThrowIfNull(index);
            _index = index;
        }

        public HnswIndex<T> Index => _index;

        public bool TryAcquire()
        {
            if (Volatile.Read(ref _retired) != 0)
            {
                return false;
            }

            Interlocked.Increment(ref _leaseCount);

            // Retirement might have happened immediately after the first
            // check. Undo the lease in that case.
            if (Volatile.Read(ref _retired) == 0)
            {
                return true;
            }

            Release();
            return false;
        }

        public void Release()
        {
            int remaining =
                Interlocked.Decrement(
                    ref _leaseCount);

            if (remaining < 0)
            {
                throw new InvalidOperationException(
                    "Snapshot lease count became negative.");
            }

            if (remaining == 0 &&
                Volatile.Read(ref _retired) != 0)
            {
                DisposeIndex();
            }
        }

        public void Retire()
        {
            if (Interlocked.Exchange(
                    ref _retired,
                    1) != 0)
            {
                return;
            }

            if (Volatile.Read(ref _leaseCount) == 0)
            {
                DisposeIndex();
            }
        }

        private void DisposeIndex()
        {
            if (Interlocked.Exchange(
                    ref _disposed,
                    1) == 0)
            {
                _index.Dispose();
            }
        }
    }

    private sealed class SnapshotLease : IDisposable
    {
        private SnapshotHolder? _holder;

        public SnapshotLease(
            SnapshotHolder holder)
        {
            _holder = holder;
        }

        public HnswIndex<T> Index =>
            _holder?.Index
            ?? throw new ObjectDisposedException(
                nameof(SnapshotLease));

        public void Dispose()
        {
            SnapshotHolder? holder =
                Interlocked.Exchange(
                    ref _holder,
                    null);

            holder?.Release();
        }
    }
}
```

# Usage

```csharp
IHnswValueCodec<MyDocument> codec =
    new JsonValueCodec<MyDocument>(
        ApplicationJsonContext.Default.MyDocument);

await using var store =
    CrashSafeHnswStore<MyDocument>.OpenOrCreate(
        snapshotPath: "data/documents.hnsw",
        dimensions: 768,
        distanceMetric:
            new NormalizedCosineDistance(),
        vectorPreprocessor:
            UnitLengthVectorPreprocessor.Instance,
        valueCodec: codec,
        options: new HnswOptions
        {
            M = 16,
            EfConstruction = 200,
            DefaultEfSearch = 100,
            RandomSeed = 42
        });
```

Insert one document:

```csharp
var document = new MyDocument(
    DocumentId: "document-123",
    Title: "Copy-on-write HNSW snapshots");

int nodeId = await store.AddAsync(
    document,
    embedding);
```

Searches continue using the previously published snapshot while the next snapshot is being constructed:

```csharp
IReadOnlyList<HnswSearchResult<MyDocument>> results =
    store.Search(
        queryEmbedding,
        k: 10,
        efSearch: 100);
```

# Batch insertion

Cloning the whole index for every vector is generally too expensive. Batch many mutations into a single snapshot:

```csharp
var pendingDocuments =
    new List<(MyDocument Document, float[] Embedding)>
    {
        (
            new MyDocument("doc-1", "First"),
            embedding1
        ),
        (
            new MyDocument("doc-2", "Second"),
            embedding2
        ),
        (
            new MyDocument("doc-3", "Third"),
            embedding3
        )
    };

await store.ApplyBatchAsync(
    index =>
    {
        foreach (var item in pendingDocuments)
        {
            index.Add(
                item.Document,
                item.Embedding);
        }
    });
```

The entire batch is visible at once. If any insertion or persistence operation fails, none of the batch is published.

# Failure behavior

The operation order is deliberate:

```text
1. Acquire current snapshot
2. Clone it
3. Modify the clone
4. Write clone to temporary file
5. Flush temporary file
6. Replace the persisted snapshot
7. Atomically publish the in-memory snapshot
8. Retire the old snapshot
```

Therefore:

| Failure point | Outcome |
|---|---|
| Cloning fails | Old snapshot remains active |
| Mutation fails | Old snapshot remains active |
| Temporary-file write fails | Old snapshot remains active |
| Checksum or serialization fails | Old snapshot remains active |
| File replacement fails | Old snapshot remains active |
| Crash before replacement | Restart loads old snapshot |
| Crash after replacement | Restart loads new snapshot |
| Exception before in-memory exchange | Current process still uses old snapshot |
| Successful exchange | New readers use new snapshot |
| Existing readers | Finish safely on old snapshot |

`File.Replace` replaces the destination and can retain a backup file; .NET documents it as replacing one file with another and optionally creating a backup. [Microsoft Learn](https://learn.microsoft.com/en-us/dotnet/api/system.io.file.replace?view=net-10.0\&utm_source=chatgpt.com)

# Recovery from a backup

The implementation retains:

```text
documents.hnsw
.documents.hnsw.backup
```

You can add recovery during startup:

```csharp
public static string ResolveSnapshotPath(
    string primaryPath)
{
    string fullPrimary =
        Path.GetFullPath(primaryPath);

    string directory =
        Path.GetDirectoryName(fullPrimary)
        ?? throw new ArgumentException(
            "The path has no parent directory.",
            nameof(primaryPath));

    string backupPath = Path.Combine(
        directory,
        $".{Path.GetFileName(fullPrimary)}.backup");

    if (File.Exists(fullPrimary))
    {
        return fullPrimary;
    }

    if (File.Exists(backupPath))
    {
        File.Move(
            backupPath,
            fullPrimary);

        return fullPrimary;
    }

    return fullPrimary;
}
```

Use the resolved path before `OpenOrCreate`.

# Important limitations

This is **snapshot crash safety**, not an efficient high-throughput transaction engine.

Its costs are:

- complete graph cloning,
- temporary memory roughly equal to another index,
- complete snapshot serialization,
- temporary disk space for the replacement file,
- one serialized writer.

For sustained ingestion, the typical next design is:

```text
Immutable HNSW snapshot
        +
write-ahead log of additions/deletions
        +
small mutable delta index
        +
periodic snapshot compaction
```

That avoids copying the complete graph for every batch while preserving recovery guarantees. Also, filesystem replacement and metadata durability have platform- and filesystem-specific details; keeping temporary and destination files in the same directory avoids an accidental cross-filesystem move, while `Flush(true)` requests that buffered data be flushed before publication.

# Best way to add a lot of document in the store when building the index before production usage (mostly read operation)

For a large initial build, do **not** call `CrashSafeHnswStore.AddAsync` for every document. That would clone and persist the entire index for each insertion.

The best pattern is:

1. Build a plain `HnswIndex<T>` offline.
2. Add all documents directly.
3. Save one final snapshot.
4. Open that snapshot through `CrashSafeHnswStore<T>` for production reads.
5. Use copy-on-write batches only for later incremental updates.

## Offline bulk builder

```csharp
public static class HnswBulkBuilder
{
    public static void Build<T>(
        string destinationPath,
        int dimensions,
        IEnumerable<(T Value, float[] Vector)> documents,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        IHnswValueCodec<T> valueCodec,
        HnswOptions options,
        Action<int>? progress = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(destinationPath);
        ArgumentNullException.ThrowIfNull(documents);
        ArgumentNullException.ThrowIfNull(distanceMetric);
        ArgumentNullException.ThrowIfNull(vectorPreprocessor);
        ArgumentNullException.ThrowIfNull(valueCodec);
        ArgumentNullException.ThrowIfNull(options);

        using var index = new HnswIndex<T>(
            dimensions,
            distanceMetric,
            options,
            vectorPreprocessor);

        int count = 0;

        foreach ((T value, float[] vector) in documents)
        {
            index.Add(value, vector);

            count++;

            if (count % 10_000 == 0)
            {
                progress?.Invoke(count);
            }
        }

        index.Save(destinationPath, valueCodec);

        progress?.Invoke(count);
    }
}
```

Usage:

```csharp
IHnswValueCodec<MyDocument> codec =
    new JsonValueCodec<MyDocument>(
        ApplicationJsonContext.Default.MyDocument);

var options = new HnswOptions
{
    M = 16,
    EfConstruction = 300,
    DefaultEfSearch = 100,
    RandomSeed = 42
};

HnswBulkBuilder.Build(
    destinationPath: "data/documents.hnsw",
    dimensions: 768,
    documents: LoadDocumentsAndEmbeddings(),
    distanceMetric: new NormalizedCosineDistance(),
    vectorPreprocessor:
        UnitLengthVectorPreprocessor.Instance,
    valueCodec: codec,
    options: options,
    progress: count =>
        Console.WriteLine($"Indexed {count:N0} documents."));
```

The input could be streamed from a database or file:

```csharp
static IEnumerable<(MyDocument Value, float[] Vector)>
    LoadDocumentsAndEmbeddings()
{
    foreach (DatabaseRecord record in ReadDatabaseRecords())
    {
        yield return (
            new MyDocument(
                record.DocumentId,
                record.Title),
            record.Embedding);
    }
}
```

This avoids keeping all input documents in memory at once.

## Publish after building

Build to a temporary or versioned path:

```csharp
string versionedPath =
    $"data/documents-{DateTime.UtcNow:yyyyMMddHHmmss}.hnsw";

HnswBulkBuilder.Build(
    versionedPath,
    dimensions: 768,
    documents: LoadDocumentsAndEmbeddings(),
    distanceMetric: new NormalizedCosineDistance(),
    vectorPreprocessor:
        UnitLengthVectorPreprocessor.Instance,
    valueCodec: codec,
    options: options);
```

Validate it before publishing:

```csharp
using (HnswIndex<MyDocument> validationIndex =
       HnswIndex<MyDocument>.Load(
           versionedPath,
           new NormalizedCosineDistance(),
           UnitLengthVectorPreprocessor.Instance,
           codec))
{
    Console.WriteLine(
        $"Validated {validationIndex.ActiveCount:N0} documents.");

    IReadOnlyList<HnswSearchResult<MyDocument>> results =
        validationIndex.Search(
            testQueryEmbedding,
            k: 10);

    if (results.Count == 0)
    {
        throw new InvalidOperationException(
            "The validation query returned no results.");
    }
}
```

Then atomically promote it:

```csharp
static void PublishSnapshot(
    string builtPath,
    string productionPath)
{
    string fullProductionPath =
        Path.GetFullPath(productionPath);

    string? directory =
        Path.GetDirectoryName(fullProductionPath);

    if (string.IsNullOrEmpty(directory))
    {
        throw new ArgumentException(
            "Production path must have a parent directory.",
            nameof(productionPath));
    }

    Directory.CreateDirectory(directory);

    string stagingPath = Path.Combine(
        directory,
        $".{Path.GetFileName(productionPath)}." +
        $"{Guid.NewGuid():N}.staging");

    File.Copy(
        builtPath,
        stagingPath,
        overwrite: false);

    using (var stream = new FileStream(
               stagingPath,
               FileMode.Open,
               FileAccess.ReadWrite,
               FileShare.None))
    {
        stream.Flush(flushToDisk: true);
    }

    if (File.Exists(fullProductionPath))
    {
        string backupPath =
            fullProductionPath + ".backup";

        File.Replace(
            stagingPath,
            fullProductionPath,
            backupPath,
            ignoreMetadataErrors: false);
    }
    else
    {
        File.Move(
            stagingPath,
            fullProductionPath);
    }
}
```

```csharp
PublishSnapshot(
    versionedPath,
    "data/documents.hnsw");
```

## Open it for production

```csharp
await using var store =
    CrashSafeHnswStore<MyDocument>.OpenOrCreate(
        snapshotPath: "data/documents.hnsw",
        dimensions: 768,
        distanceMetric:
            new NormalizedCosineDistance(),
        vectorPreprocessor:
            UnitLengthVectorPreprocessor.Instance,
        valueCodec: codec,
        options: options);
```

At this point, the workload can be mostly reads:

```csharp
IReadOnlyList<HnswSearchResult<MyDocument>> results =
    store.Search(
        queryEmbedding,
        k: 10,
        efSearch: 100);
```

## For sharded indexes

Build each shard independently. This is the easiest way to parallelize the initial build.

```csharp
public static async Task BuildShardsAsync<T>(
    int shardCount,
    int dimensions,
    IReadOnlyList<IEnumerable<(T Value, float[] Vector)>>
        shardDocuments,
    Func<int, string> pathFactory,
    IDistanceMetric distanceMetric,
    IVectorPreprocessor vectorPreprocessor,
    IHnswValueCodec<T> valueCodec,
    Func<int, HnswOptions> optionsFactory,
    CancellationToken cancellationToken = default)
{
    if (shardDocuments.Count != shardCount)
    {
        throw new ArgumentException(
            "One document sequence is required per shard.",
            nameof(shardDocuments));
    }

    await Parallel.ForEachAsync(
        Enumerable.Range(0, shardCount),
        new ParallelOptions
        {
            MaxDegreeOfParallelism =
                Math.Min(
                    shardCount,
                    Environment.ProcessorCount),
            CancellationToken = cancellationToken
        },
        (shardIndex, _) =>
        {
            HnswBulkBuilder.Build(
                pathFactory(shardIndex),
                dimensions,
                shardDocuments[shardIndex],
                distanceMetric,
                vectorPreprocessor,
                valueCodec,
                optionsFactory(shardIndex));

            return ValueTask.CompletedTask;
        });
}
```

Each individual HNSW index should generally be built by one writer, but separate shards can be constructed concurrently.

## Recommended production workflow

```text
Export documents and embeddings
        ↓
Partition into shards
        ↓
Build each HNSW index offline
        ↓
Save each snapshot once
        ↓
Load and run validation queries
        ↓
Run recall benchmark
        ↓
Atomically publish snapshots
        ↓
Start or reload production readers
```

For the initial build, set `EfConstruction` higher than you might for continuous ingestion because build latency matters less than graph quality:

```csharp
new HnswOptions
{
    M = 16,
    EfConstruction = 300,
    DefaultEfSearch = 100
}
```

The exact values should come from your recall benchmark. The central principle is: **construct once, validate once, persist once, then serve many reads.**

