namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Exact Search Result
/// </summary>
/// <param name="VectorId">the ID of the vector</param>
/// <param name="Distance">the distance to the query vector</param>
public readonly record struct ExactSearchResult(
    int VectorId,
    float Distance);