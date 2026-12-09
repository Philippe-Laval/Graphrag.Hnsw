namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Represents a benchmark query with its input vector and expected exact search results.
/// </summary>
/// <param name="Vector">Query embedding vector used as the search input.</param>
/// <param name="ExactResults">Expected exact nearest-neighbor results used as the benchmark baseline.</param>
public sealed record BenchmarkQuery(
    float[] Vector,
    IReadOnlyList<ExactSearchResult> ExactResults);
