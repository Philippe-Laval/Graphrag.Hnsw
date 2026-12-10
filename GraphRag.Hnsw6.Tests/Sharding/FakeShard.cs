using GraphRag.Hnsw6.Interfaces;

namespace GraphRag.Hnsw6.Tests.Sharding;

// Configurable in-memory shard used to exercise the ShardedHnswIndex coordinator.
internal sealed class FakeShard : IHnswShard<string>
{
    public FakeShard(string name, params HnswSearchResult<string>[] results)
    {
        Name = name;
        Results = results;
    }

    public string Name { get; }

    public HnswSearchResult<string>[] Results { get; set; }

    public Exception? SearchException { get; set; }

    public Exception? DisposeException { get; set; }

    public TimeSpan SearchDelay { get; set; }

    public int NextNodeId { get; set; }

    public int ActiveCount { get; set; }

    public int? LastRequestedK { get; private set; }

    public int? LastEfSearch { get; private set; }

    public float[]? LastQuery { get; private set; }

    public int SaveCalls { get; private set; }

    public int DisposeCalls { get; private set; }

    public List<(string Value, float[] Vector)> Added { get; } = [];

    public List<int> Deleted { get; } = [];

    public List<int> Restored { get; } = [];

    public ConcurrencyTracker? Tracker { get; set; }

    public Func<Task>? OnSearch { get; set; }

    public ValueTask<int> AddAsync(string value, ReadOnlyMemory<float> vector, CancellationToken cancellationToken = default)
    {
        Added.Add((value, vector.ToArray()));
        return ValueTask.FromResult(NextNodeId++);
    }

    public ValueTask<bool> DeleteAsync(int localNodeId, CancellationToken cancellationToken = default)
    {
        Deleted.Add(localNodeId);
        return ValueTask.FromResult(true);
    }

    public ValueTask<bool> RestoreAsync(int localNodeId, CancellationToken cancellationToken = default)
    {
        Restored.Add(localNodeId);
        return ValueTask.FromResult(true);
    }

    public async ValueTask<IReadOnlyList<HnswSearchResult<string>>> SearchAsync(
        ReadOnlyMemory<float> query,
        int k,
        int? efSearch = null,
        CancellationToken cancellationToken = default)
    {
        LastRequestedK = k;
        LastEfSearch = efSearch;
        LastQuery = query.ToArray();

        Tracker?.Enter();

        try
        {
            if (OnSearch is not null)
            {
                await OnSearch();
            }

            if (SearchDelay > TimeSpan.Zero)
            {
                await Task.Delay(SearchDelay, cancellationToken);
            }

            if (SearchException is not null)
            {
                throw SearchException;
            }

            return Results;
        }
        finally
        {
            Tracker?.Exit();
        }
    }

    public ValueTask<int> GetActiveCountAsync(CancellationToken cancellationToken = default) =>
        ValueTask.FromResult(ActiveCount);

    public ValueTask SaveAsync(CancellationToken cancellationToken = default)
    {
        SaveCalls++;
        return ValueTask.CompletedTask;
    }

    public ValueTask DisposeAsync()
    {
        DisposeCalls++;

        if (DisposeException is not null)
        {
            throw DisposeException;
        }

        return ValueTask.CompletedTask;
    }
}

// Tracks the peak number of searches running at the same time across several shards.
internal sealed class ConcurrencyTracker
{
    private int _current;
    private int _max;

    public int Max => Volatile.Read(ref _max);

    public void Enter()
    {
        int now = Interlocked.Increment(ref _current);

        int observed;
        while (now > (observed = Volatile.Read(ref _max)))
        {
            Interlocked.CompareExchange(ref _max, now, observed);
        }
    }

    public void Exit() => Interlocked.Decrement(ref _current);
}

internal sealed class DelegateShardRouter(Func<string, int, int> select) : IShardRouter
{
    public int SelectShard(string routingKey, int shardCount) => select(routingKey, shardCount);
}
