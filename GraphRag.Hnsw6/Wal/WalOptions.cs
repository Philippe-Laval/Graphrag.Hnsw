namespace GraphRag.Hnsw6.Wal;

/// <summary>
/// Controls when the write-ahead log forces data to stable storage.
/// </summary>
public enum WalDurabilityMode
{
    /// <summary>
    /// Flush to disk (fsync) after every committed batch. Safest and slowest.
    /// </summary>
    Always,

    /// <summary>
    /// Flush to disk at most once per <see cref="WalOptions.FlushInterval"/>.
    /// A power loss may lose the last interval of acknowledged writes.
    /// </summary>
    Interval
}

/// <summary>
/// Configuration of the write-ahead log used by <see cref="CrashSafeHnswStore{T}"/>.
/// </summary>
public sealed record WalOptions
{
    public WalDurabilityMode DurabilityMode { get; init; } = WalDurabilityMode.Always;

    public TimeSpan FlushInterval { get; init; } = TimeSpan.FromMilliseconds(100);

    /// <summary>
    /// A new segment is started before a batch when the current one reaches this size.
    /// </summary>
    public long MaximumSegmentBytes { get; init; } = 64L * 1024 * 1024;

    /// <summary>
    /// A checkpoint (full snapshot, then log truncation) is taken once this many
    /// records have been logged since the previous checkpoint.
    /// </summary>
    public int CheckpointRecordCount { get; init; } = 10_000;

    /// <summary>
    /// Directory holding the segments. Defaults to "&lt;snapshotPath&gt;.wal".
    /// </summary>
    public string? Directory { get; init; }

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumSegmentBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(CheckpointRecordCount);
        ArgumentOutOfRangeException.ThrowIfLessThan(FlushInterval, TimeSpan.Zero);
    }
}
