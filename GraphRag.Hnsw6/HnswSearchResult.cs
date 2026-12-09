namespace GraphRag.Hnsw6;

public readonly record struct HnswSearchResult<T>(
        int NodeId,
        T Value,
        float Distance);

