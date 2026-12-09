using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Interfaces;

/// <summary>
/// The coordinator should not depend directly on HnswIndex<T>. 
/// Instead, define a transport-neutral shard interface.
/// 
/// Although the current HnswIndex<T> is synchronous, 
/// asynchronous methods make the interface suitable for remote shards later.
/// </summary>
/// <typeparam name="T"></typeparam>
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
