using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.Sharding;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests.Sharding;

[TestClass]
public sealed class ShardedHnswIndexTest
{
    private static readonly float[] Query = [1f, 0f, 0f];

    private readonly List<string> _tempDirectories = [];

    [TestCleanup]
    public void Cleanup()
    {
        foreach (string directory in _tempDirectories)
        {
            if (Directory.Exists(directory))
            {
                Directory.Delete(directory, recursive: true);
            }
        }
    }

    private string NewTempDirectory()
    {
        string directory = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        _tempDirectories.Add(directory);

        return directory;
    }

    private static HnswSearchResult<string> Hit(int nodeId, string value, float distance) =>
        new(nodeId, value, distance);

    private static InProcessHnswShard<string> CreateRealShard(string name) =>
        new (name, new HnswIndex<string>(
            3,
            new CosineDistance(),
            new HnswOptions { M = 16, EfConstruction = 200, DefaultEfSearch = 80, RandomSeed = 12345 }));

    // ------------------------------------------------------------ Constructor

    [TestMethod]
    public void Constructor_NullShards_Throws()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() => new ShardedHnswIndex<string>(null!));
    }

    [TestMethod]
    public void Constructor_EmptyShards_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() => new ShardedHnswIndex<string>([]));
    }

    [TestMethod]
    public void Constructor_NullShardElement_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() =>
            new ShardedHnswIndex<string>(new IHnswShard<string>[] { new FakeShard("a"), null! }));
    }

    [TestMethod]
    public void Constructor_InvalidOversamplingFactor_Throws()
    {
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            new ShardedHnswIndex<string>([new FakeShard("a")], shardOversamplingFactor: 0));
    }

    [TestMethod]
    public void Constructor_InvalidConcurrency_Throws()
    {
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            new ShardedHnswIndex<string>([new FakeShard("a")], maximumConcurrentShardSearches: 0));
    }

    [TestMethod]
    public async Task ShardCount_And_ShardNames_ReflectShards()
    {
        await using var index = new ShardedHnswIndex<string>([new FakeShard("a"), new FakeShard("b"), new FakeShard("c")]);

        Assert.AreEqual(3, index.ShardCount);
        CollectionAssert.AreEqual(new[] { "a", "b", "c" }, index.ShardNames.ToArray());
    }

    // -------------------------------------------------------------------- Add

    [TestMethod]
    public async Task AddAsync_RoutesToShardSelectedByRouter()
    {
        var a = new FakeShard("a");
        var b = new FakeShard("b") { NextNodeId = 10 };
        string? seenKey = null;
        int seenCount = 0;

        await using var index = new ShardedHnswIndex<string>(
            [a, b],
            new DelegateShardRouter((key, count) =>
            {
                seenKey = key;
                seenCount = count;
                return 1;
            }));

        ShardedNodeId id = await index.AddAsync("tenant-1/doc-1", "value", new[] { 1f, 2f, 3f });

        Assert.AreEqual(new ShardedNodeId(1, 10), id);
        Assert.AreEqual("tenant-1/doc-1", seenKey);
        Assert.AreEqual(2, seenCount);
        Assert.IsEmpty(a.Added);
        Assert.HasCount(1, b.Added);
        Assert.AreEqual("value", b.Added[0].Value);
        CollectionAssert.AreEqual(new[] { 1f, 2f, 3f }, b.Added[0].Vector);
    }

    [TestMethod]
    public async Task AddAsync_SameKey_AlwaysGoesToSameShard()
    {
        await using var index = new ShardedHnswIndex<string>(
            [CreateRealShard("a"), CreateRealShard("b"), CreateRealShard("c"), CreateRealShard("d")]);

        var first = await index.AddAsync("customer-7/doc-1", "v1", new[] { 1f, 0f, 0f });
        var second = await index.AddAsync("customer-7/doc-1", "v2", new[] { 0f, 0f, 1f });

        Assert.AreEqual(first.ShardIndex, second.ShardIndex);
        Assert.AreNotEqual(first.LocalNodeId, second.LocalNodeId);
    }

    [TestMethod]
    public async Task AddAsync_BlankRoutingKey_Throws()
    {
        await using var index = new ShardedHnswIndex<string>([new FakeShard("a")]);

        await Assert.ThrowsExactlyAsync<ArgumentNullException>(async () =>
            await index.AddAsync(null!, "v", Query));
        await Assert.ThrowsExactlyAsync<ArgumentException>(async () =>
            await index.AddAsync("  ", "v", Query));
    }

    [TestMethod]
    public async Task AddAsync_CancelledToken_Throws()
    {
        var shard = new FakeShard("a");
        await using var index = new ShardedHnswIndex<string>([shard]);
        using var cts = new CancellationTokenSource();
        await cts.CancelAsync();

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await index.AddAsync("key", "v", Query, cts.Token));

        Assert.IsEmpty(shard.Added);
    }

    // ------------------------------------------------------ Delete / Restore

    [TestMethod]
    public async Task DeleteAsync_And_RestoreAsync_ForwardLocalIdToOwningShard()
    {
        var a = new FakeShard("a");
        var b = new FakeShard("b");
        await using var index = new ShardedHnswIndex<string>([a, b]);

        Assert.IsTrue(await index.DeleteAsync(new ShardedNodeId(1, 5)));
        Assert.IsTrue(await index.RestoreAsync(new ShardedNodeId(0, 9)));

        CollectionAssert.AreEqual(new[] { 5 }, b.Deleted);
        CollectionAssert.AreEqual(new[] { 9 }, a.Restored);
        Assert.IsEmpty(a.Deleted);
        Assert.IsEmpty(b.Restored);
    }

    [TestMethod]
    [DataRow(-1)]
    [DataRow(2)]
    [DataRow(int.MaxValue)]
    public async Task DeleteAsync_And_RestoreAsync_UnknownShard_Throw(int shardIndex)
    {
        await using var index = new ShardedHnswIndex<string>([new FakeShard("a"), new FakeShard("b")]);

        await Assert.ThrowsExactlyAsync<ArgumentOutOfRangeException>(async () =>
            await index.DeleteAsync(new ShardedNodeId(shardIndex, 0)));
        await Assert.ThrowsExactlyAsync<ArgumentOutOfRangeException>(async () =>
            await index.RestoreAsync(new ShardedNodeId(shardIndex, 0)));
    }

    // ----------------------------------------------------------------- Search

    [TestMethod]
    public async Task SearchAsync_MergesShardsAndKeepsGlobalTopK()
    {
        var a = new FakeShard("a", Hit(0, "a0", 0.1f), Hit(1, "a1", 0.5f));
        var b = new FakeShard("b", Hit(0, "b0", 0.2f), Hit(1, "b1", 0.3f));
        await using var index = new ShardedHnswIndex<string>([a, b]);

        var response = await index.SearchAsync(Query, k: 3);

        Assert.IsFalse(response.IsPartial);
        Assert.IsEmpty(response.FailedShards);
        Assert.HasCount(3, response.Results);
        CollectionAssert.AreEqual(new[] { "a0", "b0", "b1" }, response.Results.Select(r => r.Value).ToArray());
        Assert.AreEqual(new ShardedNodeId(0, 0), response.Results[0].Id);
        Assert.AreEqual(new ShardedNodeId(1, 0), response.Results[1].Id);
        Assert.AreEqual(new ShardedNodeId(1, 1), response.Results[2].Id);
        Assert.AreEqual(0.1f, response.Results[0].Distance);
    }

    [TestMethod]
    public async Task SearchAsync_FewerResultsThanK_ReturnsAllSorted()
    {
        var a = new FakeShard("a", Hit(0, "a0", 0.4f));
        var b = new FakeShard("b", Hit(0, "b0", 0.2f));
        await using var index = new ShardedHnswIndex<string>([a, b]);

        var response = await index.SearchAsync(Query, k: 10);

        CollectionAssert.AreEqual(new[] { "b0", "a0" }, response.Results.Select(r => r.Value).ToArray());
    }

    [TestMethod]
    public async Task SearchAsync_EqualDistances_AreOrderedByShardThenLocalId()
    {
        var a = new FakeShard("a", Hit(7, "a7", 0.5f), Hit(2, "a2", 0.5f));
        var b = new FakeShard("b", Hit(1, "b1", 0.5f));
        await using var index = new ShardedHnswIndex<string>([a, b]);

        var response = await index.SearchAsync(Query, k: 3);

        CollectionAssert.AreEqual(new[] { "a2", "a7", "b1" }, response.Results.Select(r => r.Value).ToArray());
    }

    [TestMethod]
    public async Task SearchAsync_NoResults_ReturnsEmptyResponse()
    {
        await using var index = new ShardedHnswIndex<string>([new FakeShard("a"), new FakeShard("b")]);

        var response = await index.SearchAsync(Query, k: 5);

        Assert.IsEmpty(response.Results);
        Assert.IsFalse(response.IsPartial);
    }

    [TestMethod]
    [DataRow(1, 2, 2)]
    [DataRow(3, 2, 6)]
    [DataRow(3, 3, 9)]
    [DataRow(5, 1, 5)]
    public async Task SearchAsync_RequestsOversampledKFromEachShard(int k, int factor, int expectedLocalK)
    {
        var a = new FakeShard("a");
        var b = new FakeShard("b");
        await using var index = new ShardedHnswIndex<string>([a, b], shardOversamplingFactor: factor);

        await index.SearchAsync(Query, k);

        Assert.AreEqual(expectedLocalK, a.LastRequestedK);
        Assert.AreEqual(expectedLocalK, b.LastRequestedK);
    }

    [TestMethod]
    public async Task SearchAsync_HugeK_DoesNotOverflow()
    {
        var shard = new FakeShard("a");
        await using var index = new ShardedHnswIndex<string>([shard], shardOversamplingFactor: 4);

        await index.SearchAsync(Query, k: int.MaxValue);

        Assert.AreEqual(int.MaxValue, shard.LastRequestedK);
    }

    [TestMethod]
    public async Task SearchAsync_ForwardsQueryAndEfSearchToEveryShard()
    {
        var a = new FakeShard("a");
        var b = new FakeShard("b");
        await using var index = new ShardedHnswIndex<string>([a, b]);

        await index.SearchAsync(new[] { 0.5f, 0.25f, 0f }, k: 1, efSearch: 123);

        foreach (var shard in new[] { a, b })
        {
            CollectionAssert.AreEqual(new[] { 0.5f, 0.25f, 0f }, shard.LastQuery);
            Assert.AreEqual(123, shard.LastEfSearch);
        }
    }

    [TestMethod]
    [DataRow(0)]
    [DataRow(-3)]
    public async Task SearchAsync_InvalidK_Throws(int k)
    {
        await using var index = new ShardedHnswIndex<string>([new FakeShard("a")]);

        await Assert.ThrowsExactlyAsync<ArgumentOutOfRangeException>(async () =>
            await index.SearchAsync(Query, k));
    }

    [TestMethod]
    public async Task SearchAsync_CancelledToken_Throws()
    {
        await using var index = new ShardedHnswIndex<string>([new FakeShard("a")]);
        using var cts = new CancellationTokenSource();
        await cts.CancelAsync();

        await Assert.ThrowsExactlyAsync<OperationCanceledException>(async () =>
            await index.SearchAsync(Query, 1, cancellationToken: cts.Token));
    }

    [TestMethod]
    public async Task SearchAsync_MaximumConcurrency_LimitsParallelShardSearches()
    {
        var tracker = new ConcurrencyTracker();
        var shards = Enumerable.Range(0, 4)
            .Select(i => new FakeShard($"s{i}") { Tracker = tracker, SearchDelay = TimeSpan.FromMilliseconds(50) })
            .ToArray();

        await using var index = new ShardedHnswIndex<string>(shards, maximumConcurrentShardSearches: 1);

        await index.SearchAsync(Query, 1);

        Assert.AreEqual(1, tracker.Max);
    }

    [TestMethod]
    public async Task SearchAsync_WithConcurrency_SearchesShardsInParallel()
    {
        // Each shard waits until all four searches are running at once; this only completes
        // when the coordinator really starts them in parallel.
        const int shardCount = 4;
        var tracker = new ConcurrencyTracker();
        var allStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int started = 0;

        var shards = Enumerable.Range(0, shardCount)
            .Select(i => new FakeShard($"s{i}")
            {
                Tracker = tracker,
                OnSearch = async () =>
                {
                    if (Interlocked.Increment(ref started) == shardCount)
                    {
                        allStarted.SetResult();
                    }

                    await allStarted.Task;
                }
            })
            .ToArray();

        await using var index = new ShardedHnswIndex<string>(shards, maximumConcurrentShardSearches: shardCount);

        await index.SearchAsync(Query, 1).AsTask().WaitAsync(TimeSpan.FromSeconds(10));

        Assert.AreEqual(shardCount, tracker.Max);
    }

    // --------------------------------------------------------- Failure modes

    [TestMethod]
    public async Task SearchAsync_FailFast_ThrowsHnswShardException()
    {
        var inner = new InvalidOperationException("unavailable");
        var good = new FakeShard("good", Hit(0, "g", 0.1f));
        var bad = new FakeShard("bad") { SearchException = inner };
        await using var index = new ShardedHnswIndex<string>([good, bad], failureMode: ShardFailureMode.FailFast);

        var exception = await Assert.ThrowsExactlyAsync<HnswShardException>(async () =>
            await index.SearchAsync(Query, 5));

        Assert.AreEqual("bad", exception.ShardName);
        Assert.AreSame(inner, exception.InnerException);
    }

    [TestMethod]
    public async Task SearchAsync_ReturnPartialResults_ReportsFailedShardsAndKeepsOthers()
    {
        var good = new FakeShard("good", Hit(0, "g", 0.1f));
        var bad = new FakeShard("bad") { SearchException = new InvalidOperationException("unavailable") };
        await using var index = new ShardedHnswIndex<string>([good, bad], failureMode: ShardFailureMode.ReturnPartialResults);

        var response = await index.SearchAsync(Query, 5);

        Assert.IsTrue(response.IsPartial);
        CollectionAssert.AreEqual(new[] { "bad" }, response.FailedShards.ToArray());
        Assert.HasCount(1, response.Results);
        Assert.AreEqual("g", response.Results[0].Value);
    }

    [TestMethod]
    public async Task SearchAsync_ReturnPartialResults_AllShardsFail_ReturnsEmptyPartialResponse()
    {
        var a = new FakeShard("a") { SearchException = new IOException("a") };
        var b = new FakeShard("b") { SearchException = new IOException("b") };
        await using var index = new ShardedHnswIndex<string>([a, b], failureMode: ShardFailureMode.ReturnPartialResults);

        var response = await index.SearchAsync(Query, 5);

        Assert.IsTrue(response.IsPartial);
        Assert.IsEmpty(response.Results);
        CollectionAssert.AreEquivalent(new[] { "a", "b" }, response.FailedShards.ToArray());
    }

    [TestMethod]
    public async Task SearchAsync_Cancellation_IsNotConvertedToShardFailure()
    {
        var slow = new FakeShard("slow") { SearchDelay = TimeSpan.FromSeconds(30) };
        await using var index = new ShardedHnswIndex<string>([slow], failureMode: ShardFailureMode.ReturnPartialResults);
        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50));

        await Assert.ThrowsAsync<OperationCanceledException>(async () =>
            await index.SearchAsync(Query, 1, cancellationToken: cts.Token));
    }

    // ------------------------------------------------------ Count / Save / Dispose

    [TestMethod]
    public async Task GetActiveCountAsync_SumsAllShards()
    {
        await using var index = new ShardedHnswIndex<string>(
        [
            new FakeShard("a") { ActiveCount = 3 },
            new FakeShard("b") { ActiveCount = 4 },
            new FakeShard("c") { ActiveCount = 0 }
        ]);

        Assert.AreEqual(7L, await index.GetActiveCountAsync());
    }

    [TestMethod]
    public async Task GetActiveCountAsync_DoesNotOverflowInt32()
    {
        await using var index = new ShardedHnswIndex<string>(
        [
            new FakeShard("a") { ActiveCount = int.MaxValue },
            new FakeShard("b") { ActiveCount = int.MaxValue }
        ]);

        Assert.AreEqual(2L * int.MaxValue, await index.GetActiveCountAsync());
    }

    [TestMethod]
    public async Task SaveAllAsync_SavesEveryShard()
    {
        var shards = new[] { new FakeShard("a"), new FakeShard("b"), new FakeShard("c") };
        await using var index = new ShardedHnswIndex<string>(shards);

        await index.SaveAllAsync();

        foreach (var shard in shards)
        {
            Assert.AreEqual(1, shard.SaveCalls);
        }
    }

    [TestMethod]
    public async Task DisposeAsync_DisposesEveryShardOnce_AndIsIdempotent()
    {
        var shards = new[] { new FakeShard("a"), new FakeShard("b") };
        var index = new ShardedHnswIndex<string>(shards);

        await index.DisposeAsync();
        await index.DisposeAsync();

        foreach (var shard in shards)
        {
            Assert.AreEqual(1, shard.DisposeCalls);
        }
    }

    [TestMethod]
    public async Task DisposeAsync_ShardThrows_DisposesOthersAndAggregatesExceptions()
    {
        var failing = new FakeShard("a") { DisposeException = new InvalidOperationException("dispose failed") };
        var healthy = new FakeShard("b");
        var index = new ShardedHnswIndex<string>([failing, healthy]);

        var exception = await Assert.ThrowsExactlyAsync<AggregateException>(async () => await index.DisposeAsync());

        Assert.HasCount(1, exception.InnerExceptions);
        Assert.AreEqual(1, healthy.DisposeCalls);
    }

    [TestMethod]
    public async Task AfterDispose_AllOperationsThrowObjectDisposedException()
    {
        var index = new ShardedHnswIndex<string>([new FakeShard("a")]);
        await index.DisposeAsync();

        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () => await index.AddAsync("k", "v", Query));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () => await index.DeleteAsync(new ShardedNodeId(0, 0)));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () => await index.RestoreAsync(new ShardedNodeId(0, 0)));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () => await index.SearchAsync(Query, 1));
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () => await index.GetActiveCountAsync());
        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () => await index.SaveAllAsync());
    }

    // ------------------------------------------------- End to end, real shards

    [TestMethod]
    public async Task EndToEnd_WithInProcessShards_FindsExactDocumentAfterRouting()
    {
        await using var index = new ShardedHnswIndex<string>(
            [CreateRealShard("s0"), CreateRealShard("s1"), CreateRealShard("s2")]);

        var ids = new Dictionary<string, ShardedNodeId>();

        for (int i = 0; i < 30; i++)
        {
            var vector = new float[3];
            vector[i % 3] = 1f;
            vector[(i + 1) % 3] = 0.01f * (i + 1);

            ids[$"doc-{i}"] = await index.AddAsync($"tenant/doc-{i}", $"doc-{i}", vector);
        }

        Assert.AreEqual(30L, await index.GetActiveCountAsync());

        var response = await index.SearchAsync(new[] { 1f, 0.01f, 0f }, k: 3);

        Assert.IsFalse(response.IsPartial);
        Assert.HasCount(3, response.Results);
        Assert.AreEqual("doc-0", response.Results[0].Value);
        Assert.AreEqual(ids["doc-0"], response.Results[0].Id);

        for (int i = 1; i < response.Results.Count; i++)
        {
            Assert.IsGreaterThanOrEqualTo(response.Results[i - 1].Distance, response.Results[i].Distance);
        }
    }

    [TestMethod]
    public async Task EndToEnd_DeleteAndRestore_AffectSearchResults()
    {
        await using var index = new ShardedHnswIndex<string>([CreateRealShard("s0"), CreateRealShard("s1")]);

        var red = await index.AddAsync("key-red", "red", new[] { 1f, 0f, 0f });
        await index.AddAsync("key-green", "green", new[] { 0f, 1f, 0f });

        Assert.IsTrue(await index.DeleteAsync(red));
        Assert.AreEqual(1L, await index.GetActiveCountAsync());
        Assert.IsFalse((await index.SearchAsync(new[] { 1f, 0f, 0f }, 5)).Results.Any(r => r.Value == "red"));

        Assert.IsTrue(await index.RestoreAsync(red));
        Assert.AreEqual("red", (await index.SearchAsync(new[] { 1f, 0f, 0f }, 1)).Results[0].Value);
    }

    [TestMethod]
    public async Task EndToEnd_SaveAllAndReloadPersistedShards_PreservesDocuments()
    {
        const int dimensions = 5;
        const int shardCount = 4;

        string directory = NewTempDirectory();
        IHnswValueCodec<MyDocument> codec = new JsonValueCodec<MyDocument>(ApplicationJsonContext.Default.MyDocument);
        var options = new HnswOptions { M = 16, EfConstruction = 200, DefaultEfSearch = 100, RandomSeed = 42 };

        static float[] Axis(int i)
        {
            var vector = new float[dimensions];
            vector[i] = 1f;
            return vector;
        }

        IHnswShard<MyDocument> CreateShard(int i)
        {
            string path = Path.Combine(directory, $"shard-{i}.hnsw");

            HnswIndex<MyDocument> shardIndex = File.Exists(path)
                ? HnswIndex<MyDocument>.Load(path, new NormalizedCosineDistanceWithVector(), UnitLengthVectorPreprocessor.Instance, codec)
                : new HnswIndex<MyDocument>(dimensions, new NormalizedCosineDistanceWithVector(), options, UnitLengthVectorPreprocessor.Instance);

            return new InProcessHnswShard<MyDocument>($"shard-{i}", shardIndex, path, codec);
        }

        ShardedNodeId deleted;

        await using (var index = new ShardedHnswIndex<MyDocument>(Enumerable.Range(0, shardCount).Select(CreateShard)))
        {
            for (int i = 0; i < dimensions; i++)
            {
                var document = new MyDocument($"document-{i}", $"Title {i}");
                var id = await index.AddAsync(document.DocumentId, document, Axis(i));

                if (i == 4)
                {
                    deleted = id;
                    await index.DeleteAsync(id);
                }
            }

            await index.SaveAllAsync();
        }

        for (int i = 0; i < shardCount; i++)
        {
            Assert.IsTrue(File.Exists(Path.Combine(directory, $"shard-{i}.hnsw")));
        }

        await using var reloaded = new ShardedHnswIndex<MyDocument>(Enumerable.Range(0, shardCount).Select(CreateShard));

        Assert.AreEqual(4L, await reloaded.GetActiveCountAsync());

        var response = await reloaded.SearchAsync(Axis(1), k: 1);

        Assert.AreEqual("document-1", response.Results[0].Value.DocumentId);
        Assert.IsFalse((await reloaded.SearchAsync(Axis(4), k: 10)).Results.Any(r => r.Value.DocumentId == "document-4"));
    }
}
