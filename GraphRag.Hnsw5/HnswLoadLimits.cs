using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw5;

/// <summary>
/// Add defensive load limits
/// </summary>
public sealed record HnswLoadLimits
{
    public int MaximumNodes { get; init; } = 10_000_000;

    public int MaximumDimensions { get; init; } = 65_536;

    public int MaximumValueBytes { get; init; } = 16 * 1024 * 1024;

    public int MaximumMetricIdBytes { get; init; } = 1_024;

    public int MaximumPreprocessorIdBytes { get; init; } = 1_024;

    public int MaximumConnectionsPerLayer { get; init; } = 1_000_000;

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumNodes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumDimensions);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumValueBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumMetricIdBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumPreprocessorIdBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumConnectionsPerLayer);
    }
}
