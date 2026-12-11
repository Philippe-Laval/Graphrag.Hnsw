using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.Wal;

namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// Durable shard: a <see cref="CrashSafeHnswStore{T}"/> with its own snapshot and its own write-ahead log.
/// LSNs, segments and checkpoints are therefore independent from the other shards.
/// Layout: &lt;root&gt;/&lt;name&gt;/index.hnsw and &lt;root&gt;/&lt;name&gt;/index.hnsw.wal/.
/// </summary>
public sealed class CrashSafeHnswShard<T> : IHnswShard<T>
{
    private readonly CrashSafeHnswStore<T> _store;

    /// <summary>
    /// Initializes a crash-safe HNSW shard.
    /// </summary>
    /// <param name="name">The shard name.</param>
    /// <param name="store">The store used by the shard.</param>
    /// <param name="recovery">The result of write-ahead log recovery.</param>
    private CrashSafeHnswShard(string name, CrashSafeHnswStore<T> store, WalRecoveryResult recovery)
    {
        Name = name;
        _store = store;
        Recovery = recovery;
    }

    public string Name { get; }

    /// <summary>
    /// What the WAL recovery did when the shard was opened (check TailWasTruncated to log a warning).
    /// </summary>
    public WalRecoveryResult Recovery { get; }

    /// <summary>
    /// Recovers, then opens (or creates) the shard under <paramref name="rootDirectory"/>.
    /// The shard name must stay stable between restarts.
    /// </summary>
    /// <param name="rootDirectory">The root directory under which the shard directory will be created.</param>
    /// <param name="name">The shard name.</param>
    /// <param name="dimensions">The number of dimensions for the HNSW index.</param>
    /// <param name="distanceMetric">The distance metric to use for the HNSW index.</param>
    /// <param name="vectorPreprocessor">The vector preprocessor to apply to vectors before indexing.</param>
    /// <param name="valueCodec">The codec used to serialize and deserialize values.</param>
    /// <param name="walOptions">Options for the write-ahead log.</param>
    /// <param name="options">Optional HNSW options.</param>
    /// <param name="loadLimits">Optional load limits for defensive decoding of WAL records.</param>
    /// <returns>The opened or created crash-safe HNSW shard.</returns>
    public static CrashSafeHnswShard<T> OpenOrCreate(
        string rootDirectory,
        string name,
        int dimensions,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        IHnswValueCodec<T> valueCodec,
        WalOptions walOptions,
        HnswOptions? options = null,
        HnswLoadLimits? loadLimits = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(walOptions);

        if (name != Path.GetFileName(name) || name is "." or "..")
        {
            throw new ArgumentException(
                "The shard name must be a single, safe path segment.",
                nameof(name));
        }

        string shardDirectory = Path.Combine(Path.GetFullPath(rootDirectory), name);
        Directory.CreateDirectory(shardDirectory);

        string snapshotPath = Path.Combine(shardDirectory, "index.hnsw");

        // Each shard owns its WAL directory, whatever Directory the shared options carry.
        WalOptions shardWalOptions = walOptions with { Directory = snapshotPath + ".wal" };

        WalRecoveryResult recovery =
            RecoveryAtStartup.ResolveSnapshotPath(snapshotPath, shardWalOptions, loadLimits);

        CrashSafeHnswStore<T> store = CrashSafeHnswStore<T>.OpenOrCreate(
            recovery.SnapshotPath,
            dimensions,
            distanceMetric,
            vectorPreprocessor,
            valueCodec,
            options,
            loadLimits,
            shardWalOptions);

        return new CrashSafeHnswShard<T>(name, store, recovery);
    }

    public ValueTask<int> AddAsync(
        T value,
        ReadOnlyMemory<float> vector,
        CancellationToken cancellationToken = default) =>
        _store.AddAsync(value, vector, cancellationToken);

    public ValueTask<bool> DeleteAsync(
        int localNodeId,
        CancellationToken cancellationToken = default) =>
        _store.DeleteAsync(localNodeId, cancellationToken);

    public ValueTask<bool> RestoreAsync(
        int localNodeId,
        CancellationToken cancellationToken = default) =>
        _store.RestoreAsync(localNodeId, cancellationToken);

    public ValueTask<IReadOnlyList<HnswSearchResult<T>>> SearchAsync(
        ReadOnlyMemory<float> query,
        int k,
        int? efSearch = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        return ValueTask.FromResult(_store.Search(query.Span, k, efSearch));
    }

    public ValueTask<int> GetActiveCountAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        return ValueTask.FromResult(_store.ActiveCount);
    }

    /// <summary>
    /// Checkpoints this shard only: full snapshot, then truncation of this shard's WAL.
    /// </summary>
    public ValueTask SaveAsync(CancellationToken cancellationToken = default) =>
        _store.CheckpointAsync(cancellationToken);

    public ValueTask DisposeAsync() => _store.DisposeAsync();
}
