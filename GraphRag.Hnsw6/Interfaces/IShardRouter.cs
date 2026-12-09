using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Interfaces;

/// <summary>
/// Writes need a deterministic shard-selection strategy
/// </summary>
public interface IShardRouter
{
    int SelectShard(
        string routingKey,
        int shardCount);
}
