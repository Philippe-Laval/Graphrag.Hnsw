using GraphRag.Hnsw6.Interfaces;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// This adapter wraps the existing HnswIndex<T>.
/// 
/// For large local indexes, file I/O can be moved to Task.Run, 
/// but doing so is not automatically beneficial. 
/// It consumes a thread-pool thread rather than making synchronous file I/O genuinely asynchronous.
/// </summary>
/// <typeparam name="T"></typeparam>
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
