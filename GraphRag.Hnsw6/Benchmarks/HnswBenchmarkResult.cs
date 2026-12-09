namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Hnsw Benchmark Result
/// </summary>
/// <param name="Configuration"></param>
/// <param name="DatasetSize"></param>
/// <param name="QueryCount"></param>
/// <param name="K"></param>
/// <param name="MeanRecall">mean recall over all queries</param>
/// <param name="MinimumRecall">minimum recall over all queries</param>
/// <param name="MedianLatencyMilliseconds">median query latency in milliseconds</param>
/// <param name="P95LatencyMilliseconds">95th percentile query latency in milliseconds</param>
/// <param name="P99LatencyMilliseconds">99th percentile query latency in milliseconds</param>
/// <param name="MeanLatencyMilliseconds">mean query latency in milliseconds</param>
/// <param name="QueriesPerSecond">queries per second</param>
/// <param name="ConstructionTime">index construction time</param>
/// <param name="ApproximateManagedBytes">approximate managed memory usage in bytes</param>
public sealed record HnswBenchmarkResult(
    HnswBenchmarkConfiguration Configuration,
    int DatasetSize,
    int QueryCount,
    int K,
    double MeanRecall,
    double MinimumRecall,
    double MedianLatencyMilliseconds,
    double P95LatencyMilliseconds,
    double P99LatencyMilliseconds,
    double MeanLatencyMilliseconds,
    double QueriesPerSecond,
    TimeSpan ConstructionTime,
    long ApproximateManagedBytes)
{
    public override string ToString()
    {
        return
            $"{Configuration}, " +
            $"recall={MeanRecall:P2}, " +
            $"minRecall={MinimumRecall:P2}, " +
            $"p50={MedianLatencyMilliseconds:F3} ms, " +
            $"p95={P95LatencyMilliseconds:F3} ms, " +
            $"p99={P99LatencyMilliseconds:F3} ms, " +
            $"QPS={QueriesPerSecond:F1}, " +
            $"build={ConstructionTime.TotalSeconds:F2} s";
    }
}
