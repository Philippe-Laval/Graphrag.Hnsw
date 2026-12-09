using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

public sealed record HnswBenchmarkConfiguration(
    int M,
    int EfConstruction,
    int EfSearch)
{
    public override string ToString() =>
        $"M={M}, efConstruction={EfConstruction}, efSearch={EfSearch}";
}