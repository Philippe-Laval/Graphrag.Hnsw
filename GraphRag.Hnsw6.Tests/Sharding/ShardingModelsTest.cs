using GraphRag.Hnsw6.Sharding;

namespace GraphRag.Hnsw6.Tests.Sharding;

[TestClass]
public sealed class ShardingModelsTest
{
    [TestMethod]
    public void ShardedNodeId_ExposesComponents_AndSupportsDeconstruction()
    {
        var id = new ShardedNodeId(3, 42);
        var (shard, local) = id;

        Assert.AreEqual(3, id.ShardIndex);
        Assert.AreEqual(42, id.LocalNodeId);
        Assert.AreEqual(3, shard);
        Assert.AreEqual(42, local);
    }

    [TestMethod]
    public void ShardedNodeId_HasValueEquality()
    {
        Assert.AreEqual(new ShardedNodeId(1, 2), new ShardedNodeId(1, 2));
        Assert.AreNotEqual(new ShardedNodeId(1, 2), new ShardedNodeId(2, 1));
        Assert.AreNotEqual(new ShardedNodeId(1, 2), new ShardedNodeId(1, 3));
        Assert.AreEqual(new ShardedNodeId(1, 2).GetHashCode(), new ShardedNodeId(1, 2).GetHashCode());
    }

    [TestMethod]
    public void ShardedNodeId_SameLocalIdInDifferentShards_AreDistinct()
    {
        var set = new HashSet<ShardedNodeId> { new(0, 5), new(1, 5), new(0, 5) };

        Assert.HasCount(2, set);
    }

    [TestMethod]
    public void ShardedSearchResult_HasValueEquality()
    {
        var a = new ShardedSearchResult<string>(new ShardedNodeId(0, 1), "x", 0.5f);
        var b = new ShardedSearchResult<string>(new ShardedNodeId(0, 1), "x", 0.5f);
        var c = new ShardedSearchResult<string>(new ShardedNodeId(0, 1), "x", 0.6f);

        Assert.AreEqual(a, b);
        Assert.AreNotEqual(a, c);
        Assert.AreEqual("x", a.Value);
        Assert.AreEqual(0.5f, a.Distance);
        Assert.AreEqual(new ShardedNodeId(0, 1), a.Id);
    }

    [TestMethod]
    public void ShardedSearchResponse_NoFailedShards_IsNotPartial()
    {
        var response = new ShardedSearchResponse<string>([], []);

        Assert.IsFalse(response.IsPartial);
    }

    [TestMethod]
    public void ShardedSearchResponse_WithFailedShards_IsPartial()
    {
        var response = new ShardedSearchResponse<string>([], ["shard-1"]);

        Assert.IsTrue(response.IsPartial);
        Assert.HasCount(1, response.FailedShards);
    }

    [TestMethod]
    public void HnswShardException_CarriesShardNameAndInnerException()
    {
        var inner = new InvalidOperationException("boom");

        var exception = new HnswShardException("shard-7", inner);

        Assert.AreEqual("shard-7", exception.ShardName);
        Assert.AreSame(inner, exception.InnerException);
        Assert.Contains("shard-7", exception.Message);
    }

    [TestMethod]
    public void ShardFailureMode_DefaultValueIsFailFast()
    {
        Assert.AreEqual(ShardFailureMode.FailFast, default(ShardFailureMode));
    }
}
