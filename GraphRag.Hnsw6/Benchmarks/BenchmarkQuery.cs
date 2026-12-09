namespace GraphRag.Hnsw6.Benchmarks;

public sealed record BenchmarkQuery(
    float[] Vector,
    IReadOnlyList<ExactSearchResult> ExactResults);
