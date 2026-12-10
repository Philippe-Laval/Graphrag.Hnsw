using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.Sharding;
using System.Text;

namespace GraphRag.Hnsw6.Tests.Sharding;

[TestClass]
public sealed class StableHashShardRouterTest
{
    // Independent reference implementation of 64-bit FNV-1a over the UTF-16LE bytes of the key.
    // FNV-1a: start from an offset basis, then for each byte XOR it into the hash and multiply by a prime.
    // See https://en.wikipedia.org/wiki/Fowler%E2%80%93Noll%E2%80%93Vo_hash_function
    private static int ReferenceShard(string key, int shardCount)
    {
        ulong hash = 14695981039346656037UL;

        foreach (byte b in Encoding.Unicode.GetBytes(key))
        {
            hash ^= b;
            hash *= 1099511628211UL;
        }

        return (int)(hash % (uint)shardCount);
    }

    [TestMethod]
    public void ImplementsIShardRouter()
    {
        Assert.IsInstanceOfType<IShardRouter>(new StableHashShardRouter());
    }

    [TestMethod]
    public void SelectShard_Null_Throws()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() => new StableHashShardRouter().SelectShard(null!, 4));
    }

    [TestMethod]
    [DataRow(0)]
    [DataRow(-1)]
    [DataRow(int.MinValue)]
    public void SelectShard_InvalidShardCount_Throws(int shardCount)
    {
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new StableHashShardRouter().SelectShard("key", shardCount));
    }

    [TestMethod]
    [DataRow("")]
    [DataRow("a")]
    [DataRow("customer-123/document-456")]
    public void SelectShard_SingleShard_AlwaysReturnsZero(string key)
    {
        Assert.AreEqual(0, new StableHashShardRouter().SelectShard(key, 1));
    }

    [TestMethod]
    public void SelectShard_IsDeterministicAcrossInstances()
    {
        int first = new StableHashShardRouter().SelectShard("tenant-42/article-88", 16);
        int second = new StableHashShardRouter().SelectShard("tenant-42/article-88", 16);

        Assert.AreEqual(first, second);
    }

    [TestMethod]
    [DataRow("")]
    [DataRow("product-987")]
    [DataRow("tenant-42/article-88")]
    [DataRow("日本語のキー")]
    [DataRow("😀 emoji")]
    public void SelectShard_MatchesReferenceFnv1a(string key)
    {
        var router = new StableHashShardRouter();

        foreach (int shardCount in new[] { 1, 2, 3, 7, 16, 100, int.MaxValue })
        {
            Assert.AreEqual(ReferenceShard(key, shardCount), router.SelectShard(key, shardCount));
        }
    }

    [TestMethod]
    public void SelectShard_AlwaysWithinRange()
    {
        var router = new StableHashShardRouter();

        for (int i = 0; i < 5_000; i++)
        {
            int shard = router.SelectShard($"key-{i}", 7);

            Assert.IsGreaterThanOrEqualTo(0, shard);
            Assert.IsLessThan(7, shard);
        }
    }

    [TestMethod]
    public void SelectShard_DistributesKeysAcrossAllShards()
    {
        const int shardCount = 8;
        const int keyCount = 8_000;
        var router = new StableHashShardRouter();
        var counts = new int[shardCount];

        for (int i = 0; i < keyCount; i++)
        {
            counts[router.SelectShard($"document-{i}", shardCount)]++;
        }

        // The average is 1000 per shard; require a loose balance only.
        foreach (int count in counts)
        {
            Assert.IsGreaterThan(500, count);
            Assert.IsLessThan(1_500, count);
        }
    }

    [TestMethod]
    public void SelectShard_IsCaseSensitive()
    {
        var router = new StableHashShardRouter();
        var different = Enumerable.Range(0, 50)
            .Count(i => router.SelectShard($"Key{i}", 1024) != router.SelectShard($"key{i}", 1024));

        Assert.IsGreaterThan(0, different);
    }
}
