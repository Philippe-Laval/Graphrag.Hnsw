using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// Represents an exception that occurs when an HNSW shard operation fails.
/// </summary>
public sealed class HnswShardException : Exception
{
    public HnswShardException(
        string shardName,
        Exception innerException)
        : base(
            $"HNSW shard '{shardName}' failed.",
            innerException)
    {
        ShardName = shardName;
    }

    public string ShardName { get; }
}
