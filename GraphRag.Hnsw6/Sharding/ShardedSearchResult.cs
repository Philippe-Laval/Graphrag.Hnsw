namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// A search result also carries the shard-aware identifier
/// </summary>
/// <typeparam name="T">The type of the value associated with the search result.</typeparam>
/// <param name="Id">The shard-aware identifier of the search result.</param>
/// <param name="Value">The value associated with the search result.</param>
/// <param name="Distance">The distance from the query to the search result.</param>
public readonly record struct ShardedSearchResult<T>(
    ShardedNodeId Id,
    T Value,
    float Distance);
