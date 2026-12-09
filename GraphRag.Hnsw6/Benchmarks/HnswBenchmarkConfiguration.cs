using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Hnsw Benchmark Configuration
/// </summary>
/// <param name="M">graph connectivity and memory usage</param>
/// <param name="EfConstruction">graph quality and index-build cost</param>
/// <param name="EfSearch">query accuracy and latency</param>
public sealed record HnswBenchmarkConfiguration(
    int M,
    int EfConstruction,
    int EfSearch)
{
    public override string ToString() =>
        $"M={M}, efConstruction={EfConstruction}, efSearch={EfSearch}";
}