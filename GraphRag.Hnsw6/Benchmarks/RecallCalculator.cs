using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// This calculates standard set-based Recall@K. 
/// Result ordering within the top k does not affect recall.
/// </summary>
public static class RecallCalculator
{
    /// <summary>
    /// Computes recall at the top-k cutoff by comparing approximate results against the top-k exact results using
    /// vector identifiers.
    /// </summary>
    /// <param name="exactResults">Exact nearest-neighbor results ordered by relevance.</param>
    /// <param name="approximateResults">Approximate nearest-neighbor results ordered by relevance.</param>
    /// <param name="k">Number of leading results to evaluate; must be greater than zero.</param>
    /// <returns>The fraction of top-k exact vector identifiers found in the evaluated approximate results; returns 1.0 when no
    /// exact results are available within the cutoff.</returns>
    public static double RecallAtK(
        IReadOnlyList<ExactSearchResult> exactResults,
        IReadOnlyList<HnswSearchResult<BenchmarkDocument>> approximateResults,
        int k)
    {
        ArgumentNullException.ThrowIfNull(exactResults);
        ArgumentNullException.ThrowIfNull(approximateResults);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

        int denominator = Math.Min(k, exactResults.Count);

        if (denominator == 0)
        {
            return 1.0;
        }

        var exactIds = new HashSet<int>();

        for (int i = 0;
             i < denominator;
             i++)
        {
            exactIds.Add(exactResults[i].VectorId);
        }

        int approximateCount =
            Math.Min(k, approximateResults.Count);

        int matches = 0;

        for (int i = 0;
             i < approximateCount;
             i++)
        {
            int vectorId =
                approximateResults[i].Value.VectorId;

            if (exactIds.Contains(vectorId))
            {
                matches++;
            }
        }

        return (double)matches / denominator;
    }
}
