using System;
using System.Collections.Generic;
using System.Text;

/*
Interpreting the parameters

M
Higher M generally means:
- more edges per node,
- greater memory use,
- slower insertion,
- potentially better recall,
- potentially more distance calculations per search.
Common values to test are:
[8, 16, 24, 32, 48]

EfConstruction
Higher EfConstruction generally means:
- slower index construction,
- better neighbor selection during insertion,
- higher-quality graph,
- potentially better recall at the same efSearch.
Common values:
[100, 200, 400, 800]

efSearch
Higher efSearch generally means:
- more candidates evaluated per query,
- higher query latency,
- higher recall,
- no change to persisted graph structure.
Common values:
[20, 40, 80, 120, 200, 400]

Because efSearch does not require rebuilding the index, an optimized benchmark can build once for each (M, EfConstruction) pair and test multiple efSearch values against that same index.

Important benchmarking practices
Use query vectors representative of actual production traffic. Random synthetic vectors may produce very different recall characteristics.

Keep the exact search and HNSW index consistent:
- Same distance metric
- Same vector normalization
- Same dataset
- Same exclusion/filtering rules
- Same value of k 
 */


namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Configuration generator
/// </summary>
public static class HnswConfigurationGrid
{
    /// <summary>
    /// Creates benchmark configurations from the provided parameter value sets by generating all valid combinations.
    /// </summary>
    /// <remarks>Input sequences are de-duplicated and sorted before combinations are generated.</remarks>
    /// <param name="mValues">Values for M used to build configurations.</param>
    /// <param name="efConstructionValues">Values for efConstruction used to build configurations.</param>
    /// <param name="efSearchValues">Values for efSearch used to build configurations.</param>
    /// <returns>A read-only list of <see cref="HnswBenchmarkConfiguration"/> instances for each distinct, ordered combination
    /// where efConstruction is greater than or equal to M.</returns>
    public static IReadOnlyList<HnswBenchmarkConfiguration> Create(
        IEnumerable<int> mValues,
        IEnumerable<int> efConstructionValues,
        IEnumerable<int> efSearchValues)
    {
        ArgumentNullException.ThrowIfNull(mValues);
        ArgumentNullException.ThrowIfNull(efConstructionValues);
        ArgumentNullException.ThrowIfNull(efSearchValues);

        int[] ms = mValues.Distinct().Order().ToArray();
        int[] constructions =
            efConstructionValues.Distinct().Order().ToArray();
        int[] searches =
            efSearchValues.Distinct().Order().ToArray();

        var result =
            new List<HnswBenchmarkConfiguration>();

        foreach (int m in ms)
        {
            foreach (int efConstruction in constructions)
            {
                if (efConstruction < m)
                {
                    continue;
                }

                foreach (int efSearch in searches)
                {
                    result.Add(
                        new HnswBenchmarkConfiguration(
                            m,
                            efConstruction,
                            efSearch));
                }
            }
        }

        return result;
    }
}
