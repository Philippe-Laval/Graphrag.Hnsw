using GraphRag.Hnsw6.Interfaces;

namespace GraphRag.Hnsw6.Wal;

/// <summary>
/// Applies mutations to the unpublished candidate index while recording them for the write-ahead log.
/// Obtained through <see cref="CrashSafeHnswStore{T}.ApplyTransactionAsync"/>.
/// </summary>
public sealed class HnswMutationBatch<T>
{
    private readonly HnswIndex<T> _index;
    private readonly IHnswValueCodec<T> _valueCodec;
    private readonly List<WalRecord> _records = [];

    /// <summary>
    /// Initializes a mutation batch for an HNSW index.
    /// </summary>
    /// <param name="index">The index to mutate.</param>
    /// <param name="valueCodec">The codec used to serialize and deserialize index values.</param>
    internal HnswMutationBatch(HnswIndex<T> index, IHnswValueCodec<T> valueCodec)
    {
        _index = index;
        _valueCodec = valueCodec;
    }

    internal IReadOnlyList<WalRecord> Records => _records;

    /// <summary>
    /// Adds a value and its vector to the index and records the mutation in the write-ahead log.
    /// </summary>
    /// <remarks>The write-ahead log records the encoded value and raw vector for replay.</remarks>
    /// <param name="value">The value to add.</param>
    /// <param name="vector">The vector associated with the value.</param>
    /// <returns>The identifier assigned to the added node.</returns>
    /// <exception cref="InvalidOperationException">The value codec returned null.</exception>
    public int Add(T value, ReadOnlySpan<float> vector)
    {
        int nodeId = _index.Add(value, vector);

        byte[] encodedValue = _valueCodec.Encode(value)
            ?? throw new InvalidOperationException("The value codec returned null.");

        // The raw vector is logged: replay goes through the same preprocessing path.
        _records.Add(WalRecord.Add(nodeId, encodedValue, vector.ToArray()));

        return nodeId;
    }

    /// <summary>
    /// Deletes the node with the specified identifier.
    /// </summary>
    /// <remarks>Successful deletions are added to the write-ahead log.</remarks>
    /// <param name="nodeId">The identifier of the node to delete.</param>
    /// <returns><see langword="true"/> when the node is deleted; otherwise, <see langword="false"/>.</returns>
    public bool Delete(int nodeId)
    {
        bool deleted = _index.Delete(nodeId);

        if (deleted)
        {
            _records.Add(WalRecord.Delete(nodeId));
        }

        return deleted;
    }

    /// <summary>
    /// Restores a previously removed node and records the restore operation in the write-ahead log.
    /// </summary>
    /// <remarks>A restore record is added to the write-ahead log only when restoration succeeds.</remarks>
    /// <param name="nodeId">The identifier of the node to restore.</param>
    /// <returns><see langword="true"/> when the node is restored successfully; otherwise, <see langword="false"/>.</returns>
    public bool Restore(int nodeId)
    {
        bool restored = _index.Restore(nodeId);

        if (restored)
        {
            _records.Add(WalRecord.Restore(nodeId));
        }

        return restored;
    }
}
