using GraphRag.Hnsw6.Interfaces;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// A stable FNV-1a implementation
///
/// How it works:
/// 1. The hash starts from the 64-bit FNV offset basis.
/// 2. For every byte of the key (both bytes of each UTF-16 character), the hash is
///    XOR-ed with the byte, then multiplied by the 64-bit FNV prime.
/// 3. The final 64-bit hash is reduced with a modulo to get a shard index in [0, shardCount).
/// Unlike <see cref="string.GetHashCode()"/>, the result never changes between processes,
/// machines or runtime versions, so a key always maps to the same shard.
/// Note: changing shardCount remaps most keys (modulo hashing, not consistent hashing).
///
/// See: https://en.wikipedia.org/wiki/Fowler%E2%80%93Noll%E2%80%93Vo_hash_function
/// Reference: http://www.isthe.com/chongo/tech/comp/fnv/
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

    /// <summary>
    /// Selects a shard index for a routing key using a deterministic hash.
    /// </summary>
    /// <remarks>Uses FNV-1a over both UTF-16 bytes of each character to keep results deterministic across
    /// processes and runtime versions.</remarks>
    /// <param name="routingKey">Key used to compute shard selection.</param>
    /// <param name="shardCount">Total number of available shards. Must be greater than zero.</param>
    /// <returns>A zero-based shard index in the range from 0 to shardCount - 1.</returns>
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
