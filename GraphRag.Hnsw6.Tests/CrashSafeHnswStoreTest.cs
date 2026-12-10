using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests;

[TestClass]
public sealed class CrashSafeHnswStoreTest
{
    private const int Dimensions = 5;

    private static readonly HnswOptions Options = new()
    {
        M = 16,
        EfConstruction = 200,
        DefaultEfSearch = 100,
        RandomSeed = 42
    };

    private static readonly float[] SampleEmbedding = [0.1f, 0.2f, 0.3f, 0.4f, 0.5f];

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

    private static CrashSafeHnswStore<MyDocument> Open(string snapshotPath)
    {
        IHnswValueCodec<MyDocument> codec =
            new JsonValueCodec<MyDocument>(ApplicationJsonContext.Default.MyDocument);

        return CrashSafeHnswStore<MyDocument>.OpenOrCreate(
            snapshotPath: snapshotPath,
            dimensions: Dimensions,
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            vectorPreprocessor: UnitLengthVectorPreprocessor.Instance,
            valueCodec: codec,
            options: Options);
    }

    // One distinct, easily searchable direction per index.
    private static float[] Axis(int index)
    {
        var vector = new float[Dimensions];
        vector[index] = 1.0f;
        return vector;
    }

    [TestMethod]
    public async Task OpenOrCreate_NewPath_CreatesEmptyStoreAndDirectory()
    {
        string path = NewSnapshotPath();

        await using var store = Open(path);

        Assert.AreEqual(0, store.Count);
        Assert.AreEqual(0, store.ActiveCount);
        Assert.IsTrue(Directory.Exists(Path.GetDirectoryName(path)));
        Assert.IsEmpty(store.Search(SampleEmbedding, k: 5));
    }

    [TestMethod]
    public void OpenOrCreate_InvalidArguments_Throw()
    {
        var codec = new JsonValueCodec<MyDocument>(ApplicationJsonContext.Default.MyDocument);
        string path = NewSnapshotPath();

        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            CrashSafeHnswStore<MyDocument>.OpenOrCreate(
                path, 0, new NormalizedCosineDistanceWithVector(), UnitLengthVectorPreprocessor.Instance, codec));

        Assert.ThrowsExactly<ArgumentNullException>(() =>
            CrashSafeHnswStore<MyDocument>.OpenOrCreate(
                path, Dimensions, null!, UnitLengthVectorPreprocessor.Instance, codec));

        Assert.ThrowsExactly<ArgumentNullException>(() =>
            CrashSafeHnswStore<MyDocument>.OpenOrCreate(
                path, Dimensions, new NormalizedCosineDistanceWithVector(), UnitLengthVectorPreprocessor.Instance, null!));

        Assert.ThrowsExactly<ArgumentException>(() =>
            CrashSafeHnswStore<MyDocument>.OpenOrCreate(
                " ", Dimensions, new NormalizedCosineDistanceWithVector(), UnitLengthVectorPreprocessor.Instance, codec));
    }

    [TestMethod]
    public async Task AddAsync_SingleDocument_IsSearchableAndPersisted()
    {
        string path = NewSnapshotPath();
        await using var store = Open(path);

        var document = new MyDocument("document-123", "Copy-on-write HNSW snapshots", "Test");

        int nodeId = await store.AddAsync(document, SampleEmbedding);

        Assert.AreEqual(0, nodeId);
        Assert.AreEqual(1, store.Count);
        Assert.IsTrue(File.Exists(path));

        var results = store.Search(SampleEmbedding, k: 10, efSearch: 100);

        Assert.HasCount(1, results);
        Assert.AreEqual(document, results[0].Value);
        Assert.AreEqual(nodeId, results[0].NodeId);
        Assert.AreEqual(0.0, results[0].Distance, 1e-5);
    }

    [TestMethod]
    public async Task AddAsync_AssignsSequentialNodeIds()
    {
        await using var store = Open(NewSnapshotPath());

        int first = await store.AddAsync(new MyDocument("a", "A"), Axis(0));
        int second = await store.AddAsync(new MyDocument("b", "B"), Axis(1));

        Assert.AreEqual(0, first);
        Assert.AreEqual(1, second);
        Assert.AreEqual(2, store.Count);
    }

    [TestMethod]
    public async Task Search_ReturnsNearestDocumentFirst()
    {
        await using var store = Open(NewSnapshotPath());

        await store.ApplyBatchAsync(index =>
        {
            for (int i = 0; i < Dimensions; i++)
            {
                index.Add(new MyDocument($"doc-{i}", $"Axis {i}"), Axis(i));
            }
        });

        var results = store.Search([0.0f, 1.0f, 0.1f, 0.0f, 0.0f], k: 2);

        Assert.HasCount(2, results);
        Assert.AreEqual("doc-1", results[0].Value.DocumentId);
        Assert.AreEqual("doc-2", results[1].Value.DocumentId);
    }

    [TestMethod]
    public async Task ApplyBatchAsync_PublishesWholeBatch()
    {
        await using var store = Open(NewSnapshotPath());

        List<(MyDocument Document, float[] Embedding)> pending =
        [
            (new MyDocument("doc-1", "First"), Axis(0)),
            (new MyDocument("doc-2", "Second"), Axis(1)),
            (new MyDocument("doc-3", "Third"), Axis(2))
        ];

        await store.ApplyBatchAsync(index =>
        {
            foreach (var item in pending)
            {
                index.Add(item.Document, item.Embedding);
            }
        });

        Assert.AreEqual(3, store.Count);
        Assert.AreEqual(3, store.ActiveCount);
    }

    [TestMethod]
    public async Task ApplyBatchAsync_MutationThrows_NothingIsPublished()
    {
        string path = NewSnapshotPath();
        await using var store = Open(path);

        await store.AddAsync(new MyDocument("existing", "Existing"), Axis(0));
        byte[] snapshotBefore = await File.ReadAllBytesAsync(path);

        await Assert.ThrowsExactlyAsync<InvalidOperationException>(async () =>
            await store.ApplyBatchAsync(index =>
            {
                index.Add(new MyDocument("partial", "Partial"), Axis(1));
                throw new InvalidOperationException("boom");
            }));

        Assert.AreEqual(1, store.Count);
        CollectionAssert.AreEqual(snapshotBefore, await File.ReadAllBytesAsync(path));
        Assert.IsFalse(store.Search(Axis(1), k: 5).Any(r => r.Value.DocumentId == "partial"));

        // The store stays usable after a failed batch.
        await store.AddAsync(new MyDocument("next", "Next"), Axis(2));
        Assert.AreEqual(2, store.Count);
    }

    [TestMethod]
    public async Task ApplyBatchAsync_NullMutation_Throws()
    {
        await using var store = Open(NewSnapshotPath());

        Assert.ThrowsExactly<ArgumentNullException>(() => store.ApplyBatchAsync(null!));
    }

    [TestMethod]
    public async Task DeleteAsync_HidesDocumentFromSearch()
    {
        await using var store = Open(NewSnapshotPath());

        int a = await store.AddAsync(new MyDocument("a", "A"), Axis(0));
        await store.AddAsync(new MyDocument("b", "B"), Axis(1));

        Assert.IsTrue(await store.DeleteAsync(a));

        Assert.AreEqual(2, store.Count);
        Assert.AreEqual(1, store.ActiveCount);

        var results = store.Search(Axis(0), k: 5);

        Assert.HasCount(1, results);
        Assert.AreEqual("b", results[0].Value.DocumentId);
    }

    [TestMethod]
    public async Task DeleteAsync_UnknownOrAlreadyDeleted_ReturnsFalse()
    {
        await using var store = Open(NewSnapshotPath());

        int a = await store.AddAsync(new MyDocument("a", "A"), Axis(0));

        Assert.IsFalse(await store.DeleteAsync(99));
        Assert.IsTrue(await store.DeleteAsync(a));
        Assert.IsFalse(await store.DeleteAsync(a));
    }

    [TestMethod]
    public async Task RestoreAsync_MakesDeletedDocumentVisibleAgain()
    {
        await using var store = Open(NewSnapshotPath());

        int a = await store.AddAsync(new MyDocument("a", "A"), Axis(0));
        await store.DeleteAsync(a);

        Assert.IsTrue(await store.RestoreAsync(a));
        Assert.IsFalse(await store.RestoreAsync(a));

        Assert.AreEqual(1, store.ActiveCount);
        Assert.AreEqual("a", store.Search(Axis(0), k: 1)[0].Value.DocumentId);
    }

    [TestMethod]
    public async Task Reopen_LoadsPersistedSnapshot()
    {
        string path = NewSnapshotPath();

        await using (var store = Open(path))
        {
            await store.AddAsync(new MyDocument("a", "A", "Cat"), Axis(0));
            int deletedId = await store.AddAsync(new MyDocument("b", "B"), Axis(1));
            await store.AddAsync(new MyDocument("c", "C"), Axis(2));
            await store.DeleteAsync(deletedId);
        }

        await using var reopened = Open(path);

        Assert.AreEqual(3, reopened.Count);
        Assert.AreEqual(2, reopened.ActiveCount);

        var results = reopened.Search(Axis(0), k: 5);

        Assert.HasCount(2, results);
        Assert.AreEqual(new MyDocument("a", "A", "Cat"), results[0].Value);
        Assert.IsFalse(results.Any(r => r.Value.DocumentId == "b"));
    }

    [TestMethod]
    public async Task AddAsync_Cancelled_Throws_AndLeavesStoreUnchanged()
    {
        await using var store = Open(NewSnapshotPath());

        using var cts = new CancellationTokenSource();
        await cts.CancelAsync();

        await Assert.ThrowsAsync<OperationCanceledException>(async () =>
            await store.AddAsync(new MyDocument("a", "A"), Axis(0), cts.Token));

        Assert.AreEqual(0, store.Count);
    }

    [TestMethod]
    public async Task AddAsync_WrongDimensions_Throws_AndLeavesStoreUnchanged()
    {
        string path = NewSnapshotPath();
        await using var store = Open(path);

        await Assert.ThrowsAsync<ArgumentException>(async () =>
            await store.AddAsync(new MyDocument("a", "A"), new float[Dimensions + 1]));

        Assert.AreEqual(0, store.Count);
        Assert.IsFalse(File.Exists(path));
    }

    [TestMethod]
    public async Task Search_ConcurrentWithWrites_AlwaysSeesConsistentSnapshot()
    {
        await using var store = Open(NewSnapshotPath());

        await store.AddAsync(new MyDocument("seed", "Seed"), Axis(0));

        using var cts = new CancellationTokenSource();

        var readers = Enumerable.Range(0, 4).Select(_ => Task.Run(() =>
        {
            int observed = 0;

            while (!cts.IsCancellationRequested)
            {
                var results = store.Search(Axis(0), k: 5);

                if (results.Count == 0 || results[0].Value.DocumentId != "seed")
                {
                    return -1;
                }

                observed++;
            }

            return observed;
        })).ToArray();

        for (int i = 0; i < 20; i++)
        {
            await store.AddAsync(new MyDocument($"doc-{i}", "Doc"), Axis(1 + i % 4));
        }

        await cts.CancelAsync();
        int[] observations = await Task.WhenAll(readers);

        CollectionAssert.DoesNotContain(observations, -1);
        Assert.AreEqual(21, store.Count);
    }

    [TestMethod]
    public async Task ConcurrentWriters_AreSerialized_AndAllApplied()
    {
        await using var store = Open(NewSnapshotPath());

        await Task.WhenAll(Enumerable.Range(0, 10).Select(i =>
            store.AddAsync(new MyDocument($"doc-{i}", "Doc"), Axis(i % Dimensions)).AsTask()));

        Assert.AreEqual(10, store.Count);
    }

    [TestMethod]
    public async Task DisposeAsync_IsIdempotent_AndBlocksFurtherUse()
    {
        var store = Open(NewSnapshotPath());

        await store.DisposeAsync();
        await store.DisposeAsync();

        Assert.ThrowsExactly<ObjectDisposedException>(() => store.Search(SampleEmbedding, k: 1));

        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () =>
            await store.AddAsync(new MyDocument("a", "A"), Axis(0)));

        await Assert.ThrowsExactlyAsync<ObjectDisposedException>(async () =>
            await store.ApplyBatchAsync(_ => { }));
    }
}
