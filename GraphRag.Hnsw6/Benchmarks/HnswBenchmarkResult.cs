namespace GraphRag.Hnsw6.Benchmarks;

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
