using GraphRag.Hnsw6.Interfaces;
using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Text;

namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// Sharded HNSW coordinator
/// </summary>
/// <typeparam name="T"></typeparam>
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
        ShardFailureMode failureMode = ShardFailureMode.FailFast)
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
