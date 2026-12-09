using GraphRag.Hnsw6.Interfaces;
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
