using GraphRag.Hnsw6.Interfaces;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// A stable FNV-1a implementation
/// 
/// A routing key should generally be a stable application identifier:
/// customer-123/document-456
/// product-987
/// tenant-42/article-88
///
/// Using a tenant or customer prefix can also improve data locality.
/// </summary>
public sealed class StableHashShardRouter : IShardRouter
{
    private const ulong OffsetBasis =
        14695981039346656037UL;

    private const ulong Prime =
        1099511628211UL;

    public int SelectShard(
        string routingKey,
        int shardCount)
    {
        ArgumentNullException.ThrowIfNull(routingKey);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            shardCount);

        ulong hash = OffsetBasis;

        // Hash both bytes of each UTF-16 character explicitly.
        // This is deterministic across processes and runtime versions.
        foreach (char character in routingKey)
        {
            hash ^= (byte)character;
            hash *= Prime;

            hash ^= (byte)(character >> 8);
            hash *= Prime;
        }

        return (int)(hash % (uint)shardCount);
    }
}
