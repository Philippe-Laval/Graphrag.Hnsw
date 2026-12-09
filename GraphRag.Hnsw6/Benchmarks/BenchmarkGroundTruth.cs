using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Ground-truth query set
/// Exact search is expensive, so compute the exact 
/// results once and reuse them across all HNSW configurations
/// </summary>
public static class BenchmarkGroundTruth
{
    public static IReadOnlyList<BenchmarkQuery> Create(
        ExactVectorIndex exactIndex,
        IReadOnlyList<float[]> queries,
        int k)
    {
        ArgumentNullException.ThrowIfNull(exactIndex);
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

        var result = new BenchmarkQuery[queries.Count];

        for (int i = 0; i < queries.Count; i++)
        {
            float[] query = queries[i]
                ?? throw new ArgumentException(
                    $"Query {i} is null.",
                    nameof(queries));

            result[i] = new BenchmarkQuery(
                query.ToArray(),
                exactIndex.Search(query, k));
        }

        return result;
    }
}
