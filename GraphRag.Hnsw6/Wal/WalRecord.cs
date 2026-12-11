namespace GraphRag.Hnsw6.Wal;

/// <summary>
/// Wall operation
/// </summary>
internal enum WalOperation : byte
{
    Add = 1,
    Delete = 2,
    Restore = 3,

    /// <summary>
    /// Marks the end of an atomic batch. Records not followed by a commit are discarded at recovery.
    /// </summary>
    Commit = 4
}

/// <summary>
/// Represents a single write-ahead log record.
/// </summary>
internal sealed class WalRecord
{
    private static readonly byte[] EmptyBytes = [];
    private static readonly float[] EmptyVector = [];

    private WalRecord(
        WalOperation operation,
        int nodeId,
        byte[] encodedValue,
        float[] vector)
    {
        Operation = operation;
        NodeId = nodeId;
        EncodedValue = encodedValue;
        Vector = vector;
    }

    public WalOperation Operation { get; }

    public int NodeId { get; }

    /// <summary>
    /// Value encoded through the index value codec (Add only).
    /// </summary>
    public byte[] EncodedValue { get; }

    /// <summary>
    /// Raw input vector, before preprocessing (Add only).
    /// </summary>
    public float[] Vector { get; }

    /// <summary>
    /// Length, in bytes, of the serialized payload for a write-ahead log add operation.
    /// </summary>
    /// <remarks>Includes the encoded value length prefix, encoded value bytes, vector length prefix, and
    /// vector bytes.</remarks>
    public int PayloadLength =>
        Operation == WalOperation.Add
            ? sizeof(int) + EncodedValue.Length + sizeof(int) + (Vector.Length * sizeof(float))
            : 0;

    public static WalRecord Add(int nodeId, byte[] encodedValue, float[] vector)
    {
        ArgumentNullException.ThrowIfNull(encodedValue);
        ArgumentNullException.ThrowIfNull(vector);

        return new WalRecord(WalOperation.Add, nodeId, encodedValue, vector);
    }

    public static WalRecord Delete(int nodeId) =>
        new(WalOperation.Delete, nodeId, EmptyBytes, EmptyVector);

    public static WalRecord Restore(int nodeId) =>
        new(WalOperation.Restore, nodeId, EmptyBytes, EmptyVector);

    public static WalRecord Commit() =>
        new(WalOperation.Commit, 0, EmptyBytes, EmptyVector);
}
