using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.Sharding;
using GraphRag.Hnsw6.VectorPreprocessors;
using GraphRag.Hnsw6.Wal;

namespace GraphRag.Hnsw6.Tests.Sharding;

[TestClass]
public sealed class CrashSafeHnswShardTest
{
    private const int Dimensions = 5;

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

    private string NewRoot()
    {
        string root = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        _tempDirectories.Add(root);
        return root;
    }

    private static float[] Axis(int index)
    {
        var vector = new float[Dimensions];
        vector[index] = 1.0f;
        return vector;
    }

    private static CrashSafeHnswShard<MyDocument> OpenShard(
        string root,
        string name,
        WalOptions? walOptions = null) =>
        CrashSafeHnswShard<MyDocument>.OpenOrCreate(
            root,
            name,
            Dimensions,
            new NormalizedCosineDistanceWithVector(),
            UnitLengthVectorPreprocessor.Instance,
            new JsonValueCodec<MyDocument>(ApplicationJsonContext.Default.MyDocument),
            walOptions ?? new WalOptions(),
            Options);

    private static string WalDirectory(string root, string name) =>
        Path.Combine(root, name, "index.hnsw.wal");

    [TestMethod]
    public async Task Shard_IsDurableAcrossRestart()
    {
        string root = NewRoot();

        await using (var shard = OpenShard(root, "shard-0"))
        {
            await shard.AddAsync(new MyDocument("a", "A"), Axis(0));
            await shard.AddAsync(new MyDocument("b", "B"), Axis(1));
        }

        await using var reopened = OpenShard(root, "shard-0");

        Assert.AreEqual(2, await reopened.GetActiveCountAsync());
        var results = await reopened.SearchAsync(Axis(1), k: 1);
        Assert.AreEqual("b", results[0].Value.DocumentId);
    }

    [TestMethod]
    public async Task EachShard_HasItsOwnWalDirectory_AndIndependentLsns()
    {
        string root = NewRoot();

        await using var first = OpenShard(root, "shard-0");
        await using var second = OpenShard(root, "shard-1");

        for (int i = 0; i < 5; i++)
        {
            await first.AddAsync(new MyDocument($"a{i}", "A"), Axis(i % Dimensions));
        }

        await second.AddAsync(new MyDocument("b", "B"), Axis(0));

        string[] firstSegments = Directory.GetFiles(WalDirectory(root, "shard-0"), "wal-*.log");
        string[] secondSegments = Directory.GetFiles(WalDirectory(root, "shard-1"), "wal-*.log");

        Assert.HasCount(1, firstSegments);
        Assert.HasCount(1, secondSegments);

        // Both logs start at LSN 1: the sequences are independent.
        StringAssert.EndsWith(Path.GetFileName(firstSegments[0]), "00000000000000000001.log");
        StringAssert.EndsWith(Path.GetFileName(secondSegments[0]), "00000000000000000001.log");

        // The busier shard wrote a larger log.
        Assert.IsGreaterThan(
            new FileInfo(secondSegments[0]).Length,
            new FileInfo(firstSegments[0]).Length);
    }

    [TestMethod]
    public async Task SaveAsync_CheckpointsOnlyThatShard()
    {
        string root = NewRoot();

        await using var first = OpenShard(root, "shard-0");
        await using var second = OpenShard(root, "shard-1");

        await first.AddAsync(new MyDocument("a", "A"), Axis(0));
        await second.AddAsync(new MyDocument("b", "B"), Axis(1));

        await first.SaveAsync();

        Assert.IsTrue(File.Exists(Path.Combine(root, "shard-0", "index.hnsw")));
        Assert.IsFalse(File.Exists(Path.Combine(root, "shard-1", "index.hnsw")));
    }

    [TestMethod]
    public async Task TornTail_InOneShard_DoesNotAffectTheOthers()
    {
        string root = NewRoot();

        await using (var first = OpenShard(root, "shard-0"))
        await using (var second = OpenShard(root, "shard-1"))
        {
            await first.AddAsync(new MyDocument("a", "A"), Axis(0));
            await first.AddAsync(new MyDocument("b", "B"), Axis(1));
            await second.AddAsync(new MyDocument("c", "C"), Axis(2));
        }

        string segment = Directory.GetFiles(WalDirectory(root, "shard-0"), "wal-*.log").Single();
        using (var stream = new FileStream(segment, FileMode.Open, FileAccess.Write, FileShare.None))
        {
            stream.SetLength(stream.Length - 4);
        }

        await using var recoveredFirst = OpenShard(root, "shard-0");
        await using var recoveredSecond = OpenShard(root, "shard-1");

        Assert.IsTrue(recoveredFirst.Recovery.TailWasTruncated);
        Assert.IsFalse(recoveredSecond.Recovery.TailWasTruncated);
        Assert.AreEqual(1, await recoveredFirst.GetActiveCountAsync());
        Assert.AreEqual(1, await recoveredSecond.GetActiveCountAsync());
    }

    [TestMethod]
    public async Task MidLogCorruption_InOneShard_FailsThatShardOnly()
    {
        string root = NewRoot();

        await using (var first = OpenShard(root, "shard-0"))
        await using (var second = OpenShard(root, "shard-1"))
        {
            for (int i = 0; i < 3; i++)
            {
                await first.AddAsync(new MyDocument($"a{i}", "A"), Axis(i));
            }

            await second.AddAsync(new MyDocument("c", "C"), Axis(0));
        }

        string segment = Directory.GetFiles(WalDirectory(root, "shard-0"), "wal-*.log").Single();
        byte[] data = File.ReadAllBytes(segment);
        data[28 + 12] ^= 0xFF;
        File.WriteAllBytes(segment, data);

        Assert.Throws<InvalidDataException>(() => OpenShard(root, "shard-0"));

        await using var healthy = OpenShard(root, "shard-1");
        Assert.AreEqual(1, await healthy.GetActiveCountAsync());
    }

    [TestMethod]
    public async Task ShardedIndex_EndToEnd_SurvivesRestart()
    {
        string root = NewRoot();
        string[] names = ["shard-0", "shard-1", "shard-2"];
        ShardedNodeId deletedId;

        await using (var index = new ShardedHnswIndex<MyDocument>(names.Select(n => (IHnswShard<MyDocument>)OpenShard(root, n))))
        {
            for (int i = 0; i < 12; i++)
            {
                await index.AddAsync($"key-{i}", new MyDocument($"d{i}", "D"), Axis(i % Dimensions));
            }

            deletedId = await index.AddAsync("key-x", new MyDocument("x", "X"), Axis(0));
            Assert.IsTrue(await index.DeleteAsync(deletedId));

            await index.SaveAllAsync();
            await index.AddAsync("key-after", new MyDocument("after", "After"), Axis(1));

            Assert.AreEqual(13, await index.GetActiveCountAsync());
        }

        await using var reopened = new ShardedHnswIndex<MyDocument>(names.Select(n => (IHnswShard<MyDocument>)OpenShard(root, n)));

        Assert.AreEqual(13, await reopened.GetActiveCountAsync());
        Assert.IsTrue(await reopened.RestoreAsync(deletedId));
        Assert.AreEqual(14, await reopened.GetActiveCountAsync());
    }

    [TestMethod]
    public void OpenOrCreate_RejectsUnsafeShardNames()
    {
        string root = NewRoot();

        Assert.Throws<ArgumentException>(() => OpenShard(root, ".."));
        Assert.Throws<ArgumentException>(() => OpenShard(root, "a/b"));
        Assert.Throws<ArgumentException>(() => OpenShard(root, " "));
    }
}
