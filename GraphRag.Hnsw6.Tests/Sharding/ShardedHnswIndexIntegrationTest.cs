using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.Sharding;
using GraphRag.Hnsw6.VectorPreprocessors;
using GraphRag.Hnsw6.Wal;

namespace GraphRag.Hnsw6.Tests.Sharding;

[TestClass]
public sealed class ShardedHnswIndexIntegrationTest
{
    private const int Dimensions = 5;
    private const int ShardCount = 3;

    private static readonly HnswOptions Options = new()
    {
        M = 16,
        EfConstruction = 200,
        DefaultEfSearch = 100,
        RandomSeed = 42
    };

    private readonly List<string> _tempDirectories = [];

    [TestCleanup]
    public void Cleanup()
    {
        foreach (string directory in _tempDirectories)
        {
            try
            {
                if (Directory.Exists(directory))
                {
                    Directory.Delete(directory, recursive: true);
                }
            }
            catch (IOException)
            {
            }
        }
    }

    private static float[] Axis(int index)
    {
        var vector = new float[Dimensions];
        vector[index] = 1.0f;
        return vector;
    }

    private static IHnswShard<MyDocument> CreateInProcessShard(string name) =>
        new InProcessHnswShard<MyDocument>(
            name,
            new HnswIndex<MyDocument>(Dimensions, new CosineDistance(), Options));

    private static IHnswShard<MyDocument> CreateDurableShard(string root, string name) =>
        CrashSafeHnswShard<MyDocument>.OpenOrCreate(
            root,
            name,
            Dimensions,
            new NormalizedCosineDistanceWithVector(),
            UnitLengthVectorPreprocessor.Instance,
            new JsonValueCodec<MyDocument>(ApplicationJsonContext.Default.MyDocument),
            new WalOptions(),
            Options);

    /// <summary>
    /// Startup for volatile shards: nothing to recover, the shards are created empty.
    /// </summary>
    private static ShardedHnswIndex<MyDocument> StartUpInProcess() =>
        new(Enumerable.Range(0, ShardCount).Select(static i => CreateInProcessShard($"shard-{i}")));

    /// <summary>
    /// Startup for durable shards: each shard recovers its own snapshot and WAL before accepting requests.
    /// Shard names must stay stable between restarts.
    /// </summary>
    private static ShardedHnswIndex<MyDocument> StartUpDurable(string root) =>
        new(ShardNames().Select(n => CreateDurableShard(root, n)));

    private static string[] ShardNames() =>
        [.. Enumerable.Range(0, ShardCount).Select(static i => $"shard-{i}")];

    private static async Task<ShardedNodeId[]> FillAsync(ShardedHnswIndex<MyDocument> index)
    {
        var ids = new ShardedNodeId[Dimensions * 4];

        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = await index.AddAsync(
                $"key-{i}",
                new MyDocument($"doc-{i}", "content"),
                Axis(i % Dimensions));
        }

        return ids;
    }

    private static async Task AssertCoordinatorBehaviorAsync(ShardedHnswIndex<MyDocument> index)
    {
        ShardedNodeId[] ids = await FillAsync(index);

        Assert.AreEqual(ShardCount, index.ShardCount);
        Assert.AreEqual(ids.Length, await index.GetActiveCountAsync());

        // Several shards must have received data, otherwise the test would not cross shards.
        Assert.IsGreaterThan(1, ids.Select(static id => id.ShardIndex).Distinct().Count());

        // Search merges the results of every shard: documents on axis 2 come first.
        ShardedSearchResponse<MyDocument> response = await index.SearchAsync(Axis(2), k: 4);

        Assert.IsFalse(response.IsPartial);
        Assert.HasCount(4, response.Results);
        Assert.IsTrue(response.Results.All(static r => r.Distance < 0.01f));

        // A deleted node disappears from the results and from the count.
        ShardedNodeId deleted = response.Results[0].Id;
        Assert.IsTrue(await index.DeleteAsync(deleted));
        Assert.AreEqual(ids.Length - 1, await index.GetActiveCountAsync());

        response = await index.SearchAsync(Axis(2), k: 10);
        Assert.IsFalse(response.Results.Any(r => r.Id == deleted));

        // Restoring brings it back.
        Assert.IsTrue(await index.RestoreAsync(deleted));
        Assert.AreEqual(ids.Length, await index.GetActiveCountAsync());
    }

    [TestMethod]
    public async Task ShardedIndex_WithInProcessShards_RoutesSearchesDeletesAndRestores()
    {
        await using var index = StartUpInProcess();

        await AssertCoordinatorBehaviorAsync(index);
    }

    [TestMethod]
    public async Task ShardedIndex_WithCrashSafeShards_RoutesSearchesDeletesAndRestores_ThenSurvivesRestart()
    {
        string root = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        _tempDirectories.Add(root);

        await using (var index = StartUpDurable(root))
        {
            await AssertCoordinatorBehaviorAsync(index);
        }

        // Every shard has its own snapshot-free WAL directory: nothing is shared.
        foreach (string name in ShardNames())
        {
            Assert.IsTrue(Directory.Exists(Path.Combine(root, name, "index.hnsw.wal")));
        }

        // Restart without any explicit checkpoint: the WALs alone restore the state.
        await using var reopened = StartUpDurable(root);

        Assert.AreEqual(Dimensions * 4, await reopened.GetActiveCountAsync());

        ShardedSearchResponse<MyDocument> response = await reopened.SearchAsync(Axis(2), k: 4);
        Assert.HasCount(4, response.Results);
        Assert.IsTrue(response.Results.All(static r => r.Distance < 0.01f));
    }
}
