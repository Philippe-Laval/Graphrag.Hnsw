using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;
using GraphRag.Hnsw6.Wal;

namespace GraphRag.Hnsw6.Tests;

[TestClass]
public sealed class WriteAheadLogTests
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

    private string NewSnapshotPath()
    {
        string directory = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        _tempDirectories.Add(directory);

        return Path.Combine(directory, "documents.hnsw");
    }

    private static CrashSafeHnswStore<MyDocument> Open(string snapshotPath, WalOptions? walOptions = null)
    {
        IHnswValueCodec<MyDocument> codec =
            new JsonValueCodec<MyDocument>(ApplicationJsonContext.Default.MyDocument);

        return CrashSafeHnswStore<MyDocument>.OpenOrCreate(
            snapshotPath: snapshotPath,
            dimensions: Dimensions,
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            vectorPreprocessor: UnitLengthVectorPreprocessor.Instance,
            valueCodec: codec,
            options: Options,
            walOptions: walOptions ?? new WalOptions());
    }

    private static float[] Axis(int index)
    {
        var vector = new float[Dimensions];
        vector[index] = 1.0f;
        return vector;
    }

    private static string[] SegmentFiles(string snapshotPath) =>
        Directory.GetFiles(snapshotPath + ".wal", "wal-*.log")
            .OrderBy(path => path, StringComparer.Ordinal)
            .ToArray();

    private static void Truncate(string path, int bytesToRemove)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Write, FileShare.None);
        stream.SetLength(stream.Length - bytesToRemove);
    }

    [TestMethod]
    public async Task Add_IsDurableThroughTheLogWithoutSnapshot()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
            await store.AddAsync(new MyDocument("c", "C"), Axis(2));

            // No full snapshot is written per mutation anymore.
            Assert.IsFalse(File.Exists(path));
        }

        await using var reopened = Open(path);

        Assert.AreEqual(3, reopened.Count);

        var results = reopened.Search(Axis(1), k: 1);

        Assert.HasCount(1, results);
        Assert.AreEqual("b", results[0].Value.DocumentId);

        // Replay at startup
        Assert.IsTrue(File.Exists(path));
    }

    [TestMethod]
    public async Task DeleteAndRestore_AreReplayed()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
            await store.AddAsync(new MyDocument("c", "C"), Axis(2));

            Assert.IsTrue(await store.DeleteAsync(0));
            Assert.IsTrue(await store.DeleteAsync(1));
            Assert.IsTrue(await store.RestoreAsync(1));
        }

        await using var reopened = Open(path);

        Assert.AreEqual(3, reopened.Count);
        Assert.AreEqual(2, reopened.ActiveCount);
    }

    [TestMethod]
    public async Task Transaction_IsAtomic_WhenMutationThrows()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));

            await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
                await store.ApplyTransactionAsync(batch =>
                {
                    batch.Add(new MyDocument("b", "B"), Axis(1));
                    throw new InvalidOperationException("boom");
                }));

            Assert.AreEqual(1, store.Count);
        }

        await using var reopened = Open(path);

        Assert.AreEqual(1, reopened.Count);
    }

    [TestMethod]
    public async Task Transaction_PublishesWholeBatch_AndSurvivesReopen()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path))
        {
            await store.ApplyTransactionAsync(batch =>
            {
                batch.Add(new MyDocument("a", "A"), Axis(0));
                batch.Add(new MyDocument("b", "B"), Axis(1));
                batch.Delete(0);
            });
        }

        await using var reopened = Open(path);

        Assert.AreEqual(2, reopened.Count);
        Assert.AreEqual(1, reopened.ActiveCount);
    }

    [TestMethod]
    public async Task ApplyBatchAsync_IsNotSupported_WhenWalIsEnabled()
    {
        await using var store = Open(NewSnapshotPath());

        Assert.ThrowsExactly<NotSupportedException>(() => store.ApplyBatchAsync(_ => { }));
    }

    [TestMethod]
    public async Task TornTail_IsDiscarded()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
        }

        // Simulate a crash in the middle of the second batch.
        Truncate(SegmentFiles(path)[^1], bytesToRemove: 5);

        await using var reopened = Open(path);

        Assert.AreEqual(1, reopened.Count);

        // The log is usable again after the repair.
        await reopened.AddAsync(new MyDocument("c", "C"), Axis(2));
        Assert.AreEqual(2, reopened.Count);
    }

    [TestMethod]
    public async Task UncommittedBatch_IsDiscarded()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
        }

        // A commit record is 17 header bytes plus a 4-byte checksum.
        Truncate(SegmentFiles(path)[^1], bytesToRemove: 21);

        await using var reopened = Open(path);

        Assert.AreEqual(1, reopened.Count);
    }

    [TestMethod]
    public async Task CorruptionInTheMiddleOfTheLog_Throws()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
            await store.AddAsync(new MyDocument("c", "C"), Axis(2));
        }

        string segment = SegmentFiles(path)[0];
        byte[] data = File.ReadAllBytes(segment);

        // Flip a byte inside the first record (28-byte header, then the first record).
        data[28 + 20] ^= 0xFF;
        File.WriteAllBytes(segment, data);

        Assert.ThrowsExactly<InvalidDataException>(() => Open(path));
    }

    [TestMethod]
    public async Task Checkpoint_WritesSnapshotAndTruncatesTheLog()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path, new WalOptions { CheckpointRecordCount = 2 }))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            Assert.IsFalse(File.Exists(path));

            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
            Assert.IsTrue(File.Exists(path));
            Assert.HasCount(1, SegmentFiles(path));

            await store.AddAsync(new MyDocument("c", "C"), Axis(2));
        }

        await using var reopened = Open(path);

        Assert.AreEqual(3, reopened.Count);
    }

    [TestMethod]
    public async Task Replay_IsIdempotent_WhenSegmentsSurviveACheckpoint()
    {
        string path = NewSnapshotPath();
        string walDirectory = path + ".wal";
        string savedDirectory = Path.Combine(Path.GetDirectoryName(path)!, "saved-wal");

        await using (var store = Open(path))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
            await store.DeleteAsync(0);

            Directory.CreateDirectory(savedDirectory);

            // Copy the live segments while the log is still open for appending.
            foreach (string segment in SegmentFiles(path))
            {
                using var source = new FileStream(segment, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                using var target = File.Create(Path.Combine(savedDirectory, Path.GetFileName(segment)));
                source.CopyTo(target);
            }

            await store.CheckpointAsync();
        }

        // Simulate a crash after the snapshot became durable but before the segments were deleted.
        foreach (string segment in SegmentFiles(path))
        {
            File.Delete(segment);
        }

        foreach (string saved in Directory.GetFiles(savedDirectory))
        {
            File.Copy(saved, Path.Combine(walDirectory, Path.GetFileName(saved)));
        }

        await using var reopened = Open(path);

        Assert.AreEqual(2, reopened.Count);
        Assert.AreEqual(1, reopened.ActiveCount);
    }

    [TestMethod]
    public async Task SegmentRotation_KeepsEveryRecord()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path, new WalOptions { MaximumSegmentBytes = 1 }))
        {
            for (int i = 0; i < Dimensions; i++)
            {
                await store.AddAsync(new MyDocument($"d{i}", "D"), Axis(i));
            }
        }

        Assert.IsGreaterThan(1, SegmentFiles(path).Length);

        await using var reopened = Open(path);

        Assert.AreEqual(Dimensions, reopened.Count);
    }

    [TestMethod]
    public async Task IntervalDurabilityMode_RoundTrips()
    {
        string path = NewSnapshotPath();

        var options = new WalOptions
        {
            DurabilityMode = WalDurabilityMode.Interval,
            FlushInterval = TimeSpan.FromSeconds(5)
        };

        await using (var store = Open(path, options))
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
        }

        await using var reopened = Open(path, options);

        Assert.AreEqual(1, reopened.Count);
    }
}
