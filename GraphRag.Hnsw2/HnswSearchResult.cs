namespace GraphRag.Hnsw2;

public readonly record struct HnswSearchResult<T>(
        int NodeId,
        T Value,
        float Distance);

