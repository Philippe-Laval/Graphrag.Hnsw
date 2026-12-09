using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Configuration generator
/// </summary>
public static class HnswConfigurationGrid
{
    public static IReadOnlyList<HnswBenchmarkConfiguration> Create(
        IEnumerable<int> mValues,
        IEnumerable<int> efConstructionValues,
        IEnumerable<int> efSearchValues)
    {
        ArgumentNullException.ThrowIfNull(mValues);
        ArgumentNullException.ThrowIfNull(
            efConstructionValues);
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
