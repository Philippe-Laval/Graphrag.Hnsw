using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.Wal;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6;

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
    private readonly HnswWriteAheadLog? _wal;
    private readonly WalOptions? _walOptions;

    private readonly SemaphoreSlim _writerGate = new(1, 1);

    private SnapshotHolder _current;
    private int _disposed;

    /// <summary>
    /// Initializes a crash-safe HNSW store with its snapshot, 
    /// index dependencies, and write-ahead logging configuration.
    /// </summary>
    /// <param name="snapshotPath">The path of the snapshot file.</param>
    /// <param name="initialIndex">The initial HNSW index.</param>
    /// <param name="distanceMetric">The metric used to calculate distances between vectors.</param>
    /// <param name="vectorPreprocessor">The preprocessor applied to vectors before indexing or searching.</param>
    /// <param name="valueCodec">The codec used to serialize and deserialize stored values.</param>
    /// <param name="loadLimits">The limits applied when loading the snapshot.</param>
    /// <param name="wal">The write-ahead log used to protect index updates.</param>
    /// <param name="walOptions">The options controlling write-ahead logging.</param>
    private CrashSafeHnswStore(
        string snapshotPath,
        HnswIndex<T> initialIndex,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        IHnswValueCodec<T> valueCodec,
        HnswLoadLimits? loadLimits,
        HnswWriteAheadLog? wal,
        WalOptions? walOptions)
    {
        _wal = wal;
        _walOptions = walOptions;
        _snapshotPath = snapshotPath;
        _distanceMetric = distanceMetric;
        _vectorPreprocessor = vectorPreprocessor;
        _valueCodec = valueCodec;
        _loadLimits = loadLimits;
        _current = new SnapshotHolder(initialIndex);
    }

    /// <summary>
    /// Opens an existing crash-safe HNSW store from a snapshot or creates a new store when the snapshot does not exist.
    /// </summary>
    /// <param name="snapshotPath">The path of the snapshot file.</param>
    /// <param name="dimensions">The number of dimensions for vectors in a newly created index.</param>
    /// <param name="distanceMetric">The metric used to calculate distances between vectors.</param>
    /// <param name="vectorPreprocessor">The preprocessor applied to vectors before indexing or searching.</param>
    /// <param name="valueCodec">The codec used to serialize and deserialize stored values.</param>
    /// <param name="options">The options used to configure a newly created HNSW index.</param>
    /// <param name="loadLimits">The limits applied while loading a snapshot or write-ahead log.</param>
    /// <param name="walOptions">The options used to open and configure the write-ahead log.</param>
    /// <returns>A crash-safe HNSW store backed by the snapshot and optional write-ahead log.</returns>
    /// <exception cref="ArgumentException">The snapshot path is null, empty, whitespace, or has no parent directory.</exception>
    public static CrashSafeHnswStore<T> OpenOrCreate(
        string snapshotPath,
        int dimensions,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        IHnswValueCodec<T> valueCodec,
        HnswOptions? options = null,
        HnswLoadLimits? loadLimits = null,
        WalOptions? walOptions = null)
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

        HnswWriteAheadLog? wal = null;
        int replayedRecords = 0;

        // Replay the write-ahead log if it exists.
        // The log is replayed on top of the snapshot to restore the index to its last committed state.
        if (walOptions is not null)
        {
            try
            {
                wal = HnswWriteAheadLog.Open(
                    walOptions.Directory ?? fullPath + ".wal",
                    walOptions,
                    loadLimits ?? new HnswLoadLimits(),
                    out List<WalRecord> committedRecords);

                ReplayWal(index, committedRecords, valueCodec);
                replayedRecords = committedRecords.Count;
            }
            catch
            {
                wal?.Dispose();
                index.Dispose();
                throw;
            }
        }

        var store = new CrashSafeHnswStore<T>(
            fullPath,
            index,
            distanceMetric,
            vectorPreprocessor,
            valueCodec,
            loadLimits,
            wal,
            walOptions);

        if (replayedRecords > 0)
        {
            // Fold the replayed log into a fresh snapshot so the next startup is fast.
            store.CheckpointCore(CancellationToken.None);
        }

        return store;
    }

    /// <summary>
    /// Replays committed log records on a freshly loaded snapshot. Replay is idempotent:
    /// an Add whose node ID already exists is skipped, and Delete / Restore are set-state operations.
    /// </summary>
    /// <param name="index">The HNSW index to replay the log on.</param>
    /// <param name="records">The committed log records to replay.</param>
    /// <param name="valueCodec">The codec used to decode values from the log.</param>
    private static void ReplayWal(
        HnswIndex<T> index,
        List<WalRecord> records,
        IHnswValueCodec<T> valueCodec)
    {
        foreach (WalRecord record in records)
        {
            switch (record.Operation)
            {
                case WalOperation.Add:
                    int count = index.Count;

                    if (record.NodeId < count)
                    {
                        break;
                    }

                    if (record.NodeId != count)
                    {
                        throw new InvalidDataException(
                            $"The write-ahead log adds node {record.NodeId} but the index contains {count} nodes.");
                    }

                    int assignedId = index.Add(
                        valueCodec.Decode(record.EncodedValue),
                        record.Vector);

                    if (assignedId != record.NodeId)
                    {
                        throw new InvalidDataException(
                            $"Replay assigned node {assignedId} but the log recorded node {record.NodeId}.");
                    }

                    break;

                case WalOperation.Delete:
                    index.Delete(record.NodeId);
                    break;

                case WalOperation.Restore:
                    index.Restore(record.NodeId);
                    break;
            }
        }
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
    /// <param name="value">The value to add.</param>
    /// <param name="vector">The vector associated with the value.</param>
    /// <param name="cancellationToken">A token to monitor for cancellation while adding the value.</param>
    public async ValueTask<int> AddAsync(
        T value,
        ReadOnlyMemory<float> vector,
        CancellationToken cancellationToken = default)
    {
        int addedNodeId = -1;

        await ApplyTransactionAsync(
            batch =>
            {
                addedNodeId = batch.Add(
                    value,
                    vector.Span);
            },
            cancellationToken);

        return addedNodeId;
    }

    /// <summary>
    /// Deletes the node identified by the specified node ID.
    /// </summary>
    /// <param name="nodeId">The ID of the node to delete.</param>
    /// <param name="cancellationToken">A token to observe while waiting for the deletion transaction to complete.</param>
    /// <returns><see langword="true"/> if the node was deleted; otherwise, <see langword="false"/>.</returns>
    public async ValueTask<bool> DeleteAsync(
        int nodeId,
        CancellationToken cancellationToken = default)
    {
        bool deleted = false;

        await ApplyTransactionAsync(
            batch =>
            {
                deleted = batch.Delete(nodeId);
            },
            cancellationToken);

        return deleted;
    }

    /// <summary>
    /// Restores the specified node.
    /// </summary>
    /// <param name="nodeId">The identifier of the node to restore.</param>
    /// <param name="cancellationToken">A cancellation token that can be used to cancel the restore operation.</param>
    /// <returns><see langword="true"/> when the node is restored; otherwise, <see langword="false"/>.</returns>
    public async ValueTask<bool> RestoreAsync(
        int nodeId,
        CancellationToken cancellationToken = default)
    {
        bool restored = false;

        await ApplyTransactionAsync(
            batch =>
            {
                restored = batch.Restore(nodeId);
            },
            cancellationToken);

        return restored;
    }

    /// <summary>
    /// Applies several mutations to one cloned graph and publishes them
    /// together as a single transaction.
    ///
    /// Not supported when the write-ahead log is enabled because direct index
    /// mutations cannot be logged; use ApplyTransactionAsync instead.
    /// </summary>
    /// <param name="mutations">The mutations to apply to the HNSW index.</param>
    /// <param name="cancellationToken">A token to monitor for cancellation while applying the mutations.</param>
    public ValueTask ApplyBatchAsync(
        Action<HnswIndex<T>> mutations,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mutations);

        if (_wal is not null)
        {
            throw new NotSupportedException(
                "ApplyBatchAsync cannot be logged. Use ApplyTransactionAsync when the write-ahead log is enabled.");
        }

        return ApplyMutationAsync(
            index =>
            {
                mutations(index);
                return [];
            },
            cancellationToken);
    }

    /// <summary>
    /// Applies several mutations as one atomic transaction. With the write-ahead log enabled,
    /// the whole batch is logged and committed as a single unit before it becomes visible.
    /// </summary>
    /// <param name="mutations">The mutations to apply to the HNSW index.</param>
    /// <param name="cancellationToken">A token to monitor for cancellation while applying the mutations.</param>
    public ValueTask ApplyTransactionAsync(
        Action<HnswMutationBatch<T>> mutations,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mutations);

        return ApplyMutationAsync(
            index =>
            {
                var batch = new HnswMutationBatch<T>(
                    index,
                    _valueCodec);

                mutations(batch);
                return batch.Records;
            },
            cancellationToken);
    }

    /// <summary>
    /// Writes a full snapshot of the current generation and truncates the write-ahead log.
    /// Does nothing when the write-ahead log is disabled (every mutation already saves a snapshot).
    /// </summary>
    /// <param name="cancellationToken">A token to monitor for cancellation while checkpointing.</param>
    public async ValueTask CheckpointAsync(CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        if (_wal is null)
        {
            return;
        }

        await _writerGate.WaitAsync(cancellationToken);

        try
        {
            ThrowIfDisposed();
            CheckpointCore(cancellationToken);
        }
        finally
        {
            _writerGate.Release();
        }
    }

    /// <summary>
    /// Persists the current snapshot and checkpoints the write-ahead log when one is available.
    /// Must be called while holding the writer gate (or before the store is shared).
    /// </summary>
    /// <remarks>The snapshot is persisted before the write-ahead log is checkpointed.</remarks>
    /// <param name="cancellationToken">A token to monitor for cancellation while persisting the snapshot.</param>
    private void CheckpointCore(CancellationToken cancellationToken)
    {
        if (_wal is null)
        {
            return;
        }

        using SnapshotLease lease = AcquireSnapshot();

        // The snapshot must be durable before any log segment is deleted.
        PersistCandidate(
            lease.Index,
            cancellationToken);

        _wal.Checkpoint();
    }

    /// <summary>
    /// Applies a graph mutation to a cloned index, persists it, and atomically publishes the new index generation.
    /// </summary>
    /// <remarks>The mutation is durable before the candidate generation becomes visible to readers.</remarks>
    /// <param name="mutation">The function that applies the mutation to the candidate index and returns the write-ahead log records.</param>
    /// <param name="cancellationToken">The token that can be used to request cancellation of the operation.</param>
    /// <returns>A task that represents the asynchronous mutation operation.</returns>
    private async ValueTask ApplyMutationAsync(
        Func<HnswIndex<T>, IReadOnlyList<WalRecord>> mutation,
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
            IReadOnlyList<WalRecord> records = mutation(candidate);

            cancellationToken.ThrowIfCancellationRequested();

            // The mutation is made durable before it becomes visible to
            // in-memory readers: either appended to the write-ahead log
            // or persisted as a full snapshot.
            if (_wal is null)
            {
                PersistCandidate(
                    candidate,
                    cancellationToken);
            }
            else if (records.Count > 0)
            {
                _wal.Append(records);
            }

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

            if (_wal is not null
                && _walOptions is not null
                && _wal.RecordsSinceCheckpoint >= _walOptions.CheckpointRecordCount)
            {
                try
                {
                    CheckpointCore(CancellationToken.None);
                }
                catch (IOException)
                {
                    // The mutation is already durable in the log. A failed checkpoint
                    // is retried after the next mutation or by CheckpointAsync.
                }
                catch (UnauthorizedAccessException)
                {
                    // Same as above.
                }
            }
        }
        finally
        {
            candidate?.Dispose();
            _writerGate.Release();
        }
    }

    /// <summary>
    /// Creates an exact clone of the source HNSW index.
    /// </summary>
    /// <remarks>Preserves the graph structure, levels, edges, tombstones, and PRNG state.</remarks>
    /// <param name="source">The HNSW index to clone.</param>
    /// <param name="cancellationToken">The token that cancels the clone operation.</param>
    /// <returns>A new HnswIndex<T> containing the source index data.</returns>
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

    /// <summary>
    /// Persists the candidate HNSW index to a snapshot file.
    /// Creates a temporary file, flushes it to disk, and then atomically replaces the existing snapshot file.
    /// Creates a backup file (.backup) of the previous snapshot if it exists.
    /// </summary>
    /// <param name="candidate">The HNSW index to persist.</param>
    /// <param name="cancellationToken">The token that cancels the persist operation.</param>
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

            // Atomically replace the existing snapshot file with the new one.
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

    /// <summary>
    /// Replaces the destination snapshot file with a temporary snapshot file.
    /// </summary>
    /// <remarks>Moves the temporary file directly when no destination file exists. 
    /// If file replacement is unsupported, overwrites the destination as a fallback.</remarks>
    /// <param name="temporaryPath">The path of the temporary snapshot file.</param>
    /// <param name="destinationPath">The path of the snapshot file to replace.</param>
    /// <param name="backupPath">The path for storing the previous snapshot file.</param>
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

    /// <summary>
    /// Deletes the specified file if it exists, ignoring cleanup failures.
    /// </summary>
    /// <param name="path">The path of the file to delete.</param>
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
            _wal?.Dispose();
        }
        finally
        {
            _writerGate.Release();
            _writerGate.Dispose();
        }
    }

    /// <summary>
    /// Manages access to an HNSW index snapshot and disposes it when retired and no active leases remain.
    /// </summary>
    /// <remarks>Acquiring a lease prevents disposal until the lease is released. Retirement prevents new
    /// leases and defers disposal until all existing leases are released.</remarks>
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

        /// <summary>
        /// Disposes the HNSW index if it has not already been disposed.
        /// </summary>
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

    /// <summary>
    /// Represents a lease that keeps an HNSW index snapshot available until released.
    /// </summary>
    /// <remarks>Disposing the lease releases its snapshot reference. Accessing the index after disposal
    /// throws an <see cref="ObjectDisposedException"/>.</remarks>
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
