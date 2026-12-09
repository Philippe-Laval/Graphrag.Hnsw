namespace GraphRag.Hnsw6.Benchmarks;

public readonly record struct ExactSearchResult(
    int VectorId,
    float Distance);