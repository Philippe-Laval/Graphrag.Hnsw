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

    internal HnswMutationBatch(HnswIndex<T> index, IHnswValueCodec<T> valueCodec)
    {
        _index = index;
        _valueCodec = valueCodec;
    }

    internal IReadOnlyList<WalRecord> Records => _records;

    public int Add(T value, ReadOnlySpan<float> vector)
    {
        int nodeId = _index.Add(value, vector);

        byte[] encodedValue = _valueCodec.Encode(value)
            ?? throw new InvalidOperationException("The value codec returned null.");

        // The raw vector is logged: replay goes through the same preprocessing path.
        _records.Add(WalRecord.Add(nodeId, encodedValue, vector.ToArray()));

        return nodeId;
    }

    public bool Delete(int nodeId)
    {
        bool deleted = _index.Delete(nodeId);

        if (deleted)
        {
            _records.Add(WalRecord.Delete(nodeId));
        }

        return deleted;
    }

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
