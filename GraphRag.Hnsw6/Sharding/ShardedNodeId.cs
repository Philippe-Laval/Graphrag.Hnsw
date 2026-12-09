using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// Internal HNSW node IDs are only unique within one shard. 
/// A global identifier therefore contains both the shard and the local node ID
/// </summary>
/// <param name="ShardIndex">The index of the shard.</param>
/// <param name="LocalNodeId">The local node ID within the shard.</param>
public readonly record struct ShardedNodeId(
int ShardIndex,
int LocalNodeId);
