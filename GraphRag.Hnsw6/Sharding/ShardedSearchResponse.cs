namespace GraphRag.Hnsw6.Sharding;

public sealed record ShardedSearchResponse<T>(
    IReadOnlyList<ShardedSearchResult<T>> Results,
    IReadOnlyList<string> FailedShards)
{
    public bool IsPartial => FailedShards.Count > 0;
}