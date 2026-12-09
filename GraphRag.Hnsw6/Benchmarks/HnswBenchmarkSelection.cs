using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// This helper chooses the lowest-latency configuration that meets a target recall.
/// </summary>
public static class HnswBenchmarkSelection
{
    public static HnswBenchmarkResult? SelectFastest(
        IEnumerable<HnswBenchmarkResult> results,
        double minimumMeanRecall,
        double? minimumWorstCaseRecall = null)
    {
        ArgumentNullException.ThrowIfNull(results);

        if (minimumMeanRecall is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(minimumMeanRecall));
        }

        if (minimumWorstCaseRecall is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(minimumWorstCaseRecall));
        }

        return results
            .Where(result =>
                result.MeanRecall >= minimumMeanRecall)
            .Where(result =>
                minimumWorstCaseRecall is null ||
                result.MinimumRecall >=
                minimumWorstCaseRecall.Value)
            .OrderBy(result =>
                result.P95LatencyMilliseconds)
            .ThenBy(result =>
                result.MeanLatencyMilliseconds)
            .ThenBy(result =>
                result.ApproximateManagedBytes)
            .FirstOrDefault();
    }
}
