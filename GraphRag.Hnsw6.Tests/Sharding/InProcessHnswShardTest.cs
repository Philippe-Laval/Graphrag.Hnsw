using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Sharding;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests.Sharding;

[TestClass]
public sealed class InProcessHnswShardTest
{
    private static HnswIndex<string> CreateIndex() =>
        new(3, new CosineDistance(), new HnswOptions { M = 16, EfConstruction = 200, DefaultEfSearch = 80, RandomSeed = 12345 });

    private static string NewTempPath() =>
        Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".hnsw");

    [TestMethod]
    public void Constructor_InvalidArguments_Throw()
    {
        using var index = CreateIndex();

        Assert.ThrowsExactly<ArgumentNullException>(() => new InProcessHnswShard<string>(null!, index));
        Assert.ThrowsExactly<ArgumentException>(() => new InProcessHnswShard<string>(" ", index));
        Assert.ThrowsExactly<ArgumentNullException>(() => new InProcessHnswShard<string>("s", null!));
    }

    [TestMethod]
    public void Constructor_PathWithoutCodec_Throws()
    {
        using var index = CreateIndex();

        Assert.ThrowsExactly<ArgumentException>(() =>
            new InProcessHnswShard<string>("s", index, persistencePath: "x.hnsw"));
    }

    [TestMethod]
    public void Constructor_CodecWithoutPath_Throws()
    {
        using var index = CreateIndex();

        Assert.ThrowsExactly<ArgumentException>(() =>
            new InProcessHnswShard<string>("s", index, valueCodec: new Utf8StringValueCodec()));
    }

    [TestMethod]
    public async Task Name_ReturnsConfiguredName()
    {
        await using var shard = new InProcessHnswShard<string>("shard-0", CreateIndex());

        Assert.AreEqual("shard-0", shard.Name);
    }

    [TestMethod]
    public async Task AddAsync_And_SearchAsync_ReturnNearestFirst()
    {
        await using var shard = new InProcessHnswShard<string>("s", CreateIndex());

        int red = await shard.AddAsync("red", new[] { 1f, 0f, 0f });
        int orange = await shard.AddAsync("orange", new[] { 0.9f, 0.2f, 0f });
        await shard.AddAsync("green", new[] { 0f, 1f, 0f });

        var results = await shard.SearchAsync(new[] { 1f, 0.1f, 0f }, k: 2);

        Assert.HasCount(2, results);
        Assert.AreEqual(red, results[0].NodeId);
        Assert.AreEqual(orange, results[1].NodeId);
        Assert.AreEqual(3, await shard.GetActiveCountAsync());
    }

    [TestMethod]
    public async Task DeleteAsync_And_RestoreAsync_UpdateActiveCountAndSearch()
    {
        await using var shard = new InProcessHnswShard<string>("s", CreateIndex());

        int red = await shard.AddAsync("red", new[] { 1f, 0f, 0f });
        await shard.AddAsync("green", new[] { 0f, 1f, 0f });

        Assert.IsTrue(await shard.DeleteAsync(red));
        Assert.IsFalse(await shard.DeleteAsync(red));
        Assert.AreEqual(1, await shard.GetActiveCountAsync());
        Assert.IsFalse((await shard.SearchAsync(new[] { 1f, 0f, 0f }, k: 5)).Any(r => r.NodeId == red));

        Assert.IsTrue(await shard.RestoreAsync(red));
        Assert.IsFalse(await shard.RestoreAsync(red));
        Assert.AreEqual(2, await shard.GetActiveCountAsync());
    }

    [TestMethod]
    public async Task SaveAsync_WithoutPersistence_IsNoOp()
    {
        await using var shard = new InProcessHnswShard<string>("s", CreateIndex());
        await shard.AddAsync("red", new[] { 1f, 0f, 0f });

        await shard.SaveAsync();
    }

    [TestMethod]
    public async Task SaveAsync_WithPersistence_WritesLoadableSnapshot()
    {
        string path = NewTempPath();
        var codec = new Utf8StringValueCodec();

        try
        {
            await using (var shard = new InProcessHnswShard<string>("s", CreateIndex(), path, codec))
            {
                await shard.AddAsync("red", new[] { 1f, 0f, 0f });
                int green = await shard.AddAsync("green", new[] { 0f, 1f, 0f });
                await shard.DeleteAsync(green);

                await shard.SaveAsync();
            }

            Assert.IsTrue(File.Exists(path));

            using var loaded = HnswIndex<string>.Load(path, new CosineDistance(), NoOpVectorPreprocessor.Instance, codec);

            Assert.AreEqual(2, loaded.Count);
            Assert.AreEqual(1, loaded.ActiveCount);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [TestMethod]
    public async Task Operations_WithCancelledToken_Throw()
    {
        await using var shard = new InProcessHnswShard<string>("s", CreateIndex());
        using var cts = new CancellationTokenSource();
        await cts.CancelAsync();

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await shard.AddAsync("red", new[] { 1f, 0f, 0f }, cts.Token));
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await shard.DeleteAsync(0, cts.Token));
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await shard.RestoreAsync(0, cts.Token));
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await shard.SearchAsync(new[] { 1f, 0f, 0f }, 1, cancellationToken: cts.Token));
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await shard.GetActiveCountAsync(cts.Token));
        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await shard.SaveAsync(cts.Token));

        Assert.AreEqual(0, await shard.GetActiveCountAsync());
    }

    [TestMethod]
    public async Task DisposeAsync_IsIdempotent_AndBlocksFurtherUse()
    {
        var shard = new InProcessHnswShard<string>("s", CreateIndex());

        await shard.DisposeAsync();
        await shard.DisposeAsync();

        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () =>
            await shard.AddAsync("red", new[] { 1f, 0f, 0f }));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () =>
            await shard.SearchAsync(new[] { 1f, 0f, 0f }, 1));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () =>
            await shard.GetActiveCountAsync());
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () =>
            await shard.SaveAsync());
    }
}
