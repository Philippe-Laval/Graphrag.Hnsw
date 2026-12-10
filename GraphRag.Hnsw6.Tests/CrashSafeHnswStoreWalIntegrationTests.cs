using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;
using GraphRag.Hnsw6.Wal;

namespace GraphRag.Hnsw6.Tests;

/// <summary>
/// End-to-end example of the recommended way to run <see cref="CrashSafeHnswStore{T}"/> with a write-ahead log:
/// 1. at startup call <see cref="RecoveryAtStartup.ResolveSnapshotPath(string, WalOptions?, HnswLoadLimits?)"/>
///    (restores the .backup snapshot, validates the WAL, drops a torn tail, fails on mid-log corruption);
/// 2. open the store on the resolved path with the same WAL options;
/// 3. mutate through AddAsync / DeleteAsync / RestoreAsync or atomically through ApplyTransactionAsync;
/// 4. checkpoint periodically (or at graceful shutdown) to bound recovery time;
/// 5. simulate a crash and verify that nothing acknowledged is lost.
/// </summary>
[TestClass]
public sealed class CrashSafeHnswStoreWalIntegrationTests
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
        Directory.CreateDirectory(directory);
        _tempDirectories.Add(directory);

        return Path.Combine(directory, "documents.hnsw");
    }

    private static float[] Axis(int index)
    {
        var vector = new float[Dimensions];
        vector[index] = 1.0f;
        return vector;
    }

    /// <summary>
    /// The recommended startup sequence: recover first, then open with the same options.
    /// </summary>
    private static (CrashSafeHnswStore<MyDocument> Store, WalRecoveryResult Recovery) StartUp(
        string snapshotPath,
        WalOptions walOptions)
    {
        WalRecoveryResult recovery =
            RecoveryAtStartup.ResolveSnapshotPath(snapshotPath, walOptions);

        IHnswValueCodec<MyDocument> codec =
            new JsonValueCodec<MyDocument>(ApplicationJsonContext.Default.MyDocument);

        var store = CrashSafeHnswStore<MyDocument>.OpenOrCreate(
            snapshotPath: recovery.SnapshotPath,
            dimensions: Dimensions,
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            vectorPreprocessor: UnitLengthVectorPreprocessor.Instance,
            valueCodec: codec,
            options: Options,
            walOptions: walOptions);

        return (store, recovery);
    }

    [TestMethod]
    public async Task FullLifecycle_WriteCheckpointCrashRecover()
    {
        string path = NewSnapshotPath();
        var walOptions = new WalOptions
        {
            DurabilityMode = WalDurabilityMode.Always,
            CheckpointRecordCount = 1_000
        };

        // 1. First start: nothing to recover.
        var (store, recovery) = StartUp(path, walOptions);
        await using (store)
        {
            Assert.AreEqual(0, recovery.CommittedRecords);
            Assert.IsFalse(recovery.TailWasTruncated);

            // 2. Single mutations are durable once the call returns (WAL append + fsync).
            int idA = await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));

            // 3. A group of related mutations is one atomic WAL unit.
            await store.ApplyTransactionAsync(batch =>
            {
                batch.Add(new MyDocument("c", "C"), Axis(2));
                batch.Add(new MyDocument("d", "D"), Axis(3));
            });

            Assert.IsTrue(await store.DeleteAsync(idA));
            Assert.AreEqual(4, store.Count);
            Assert.AreEqual(3, store.ActiveCount);

            // 4. Checkpoint: a full snapshot is written and the log is truncated.
            await store.CheckpointAsync();
            Assert.IsTrue(File.Exists(path));

            // 5. More writes after the checkpoint live only in the WAL.
            await store.AddAsync(new MyDocument("e", "E"), Axis(4));
        }

        // 6. Restart: snapshot + WAL tail give back the exact same state.
        var (reopened, secondRecovery) = StartUp(path, walOptions);
        await using (reopened)
        {
            Assert.AreEqual(5, reopened.Count);
            Assert.AreEqual(4, reopened.ActiveCount);

            var results = reopened.Search(Axis(4), k: 1);
            Assert.HasCount(1, results);
            Assert.AreEqual("e", results[0].Value.DocumentId);

            // The deleted document is not returned.
            var deleted = reopened.Search(Axis(0), k: 5);
            Assert.IsFalse(deleted.Any(r => r.Value.DocumentId == "a"));
        }
    }

    [TestMethod]
    public async Task CrashWithTornWalTail_RecoversEveryAcknowledgedWrite()
    {
        string path = NewSnapshotPath();
        var walOptions = new WalOptions();

        var (store, _) = StartUp(path, walOptions);
        await using (store)
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
            await store.AddAsync(new MyDocument("c", "C"), Axis(2));
        }

        // Simulate a crash in the middle of the last append: a few bytes are missing.
        string segment = Directory.GetFiles(path + ".wal", "wal-*.log")
            .OrderBy(p => p, StringComparer.Ordinal)
            .Last();
        using (var stream = new FileStream(segment, FileMode.Open, FileAccess.Write, FileShare.None))
        {
            // truncate the last record, leaving only the first two intact
            stream.SetLength(stream.Length - 5);
        }

        // The recovery step reports it so the host can log a warning.
        var (reopened, recovery) = StartUp(path, walOptions);
        await using (reopened)
        {
            Assert.IsTrue(recovery.TailWasTruncated);

            // The two fully acknowledged writes survived; the torn one was never acknowledged.
            Assert.AreEqual(2, reopened.Count);

            // The store is writable again right after recovery.
            await reopened.AddAsync(new MyDocument("d", "D"), Axis(3));
            Assert.AreEqual(3, reopened.Count);
        }

        var (third, thirdRecovery) = StartUp(path, walOptions);
        await using (third)
        {
            Assert.IsFalse(thirdRecovery.TailWasTruncated);
            Assert.AreEqual(3, third.Count);
        }
    }

    [TestMethod]
    public async Task MissingSnapshot_IsRestoredFromBackup_BeforeWalReplay()
    {
        string path = NewSnapshotPath();
        var walOptions = new WalOptions();

        var (store, _) = StartUp(path, walOptions);
        await using (store)
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.CheckpointAsync();
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
        }

        // Simulate a crash between "move primary to backup" and "publish new primary".
        string backup = Path.Combine(Path.GetDirectoryName(path)!, ".documents.hnsw.backup");
        File.Move(path, backup);

        var (reopened, recovery) = StartUp(path, walOptions);
        await using (reopened)
        {
            Assert.AreEqual(Path.GetFullPath(path), recovery.SnapshotPath);
            Assert.IsTrue(File.Exists(path));
            Assert.AreEqual(2, reopened.Count);
        }
    }

    [TestMethod]
    public async Task MidLogCorruption_FailsLoudlyAtStartup()
    {
        string path = NewSnapshotPath();
        var walOptions = new WalOptions();

        var (store, _) = StartUp(path, walOptions);
        await using (store)
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));
            await store.AddAsync(new MyDocument("b", "B"), Axis(1));
            await store.AddAsync(new MyDocument("c", "C"), Axis(2));
        }

        string segment = Directory.GetFiles(path + ".wal", "wal-*.log").Single();
        byte[] data = File.ReadAllBytes(segment);
        data[28 + 12] ^= 0xFF; // flip a byte inside the first record
        File.WriteAllBytes(segment, data);

        // Never silently drop data: the host must stop and investigate.
        Assert.Throws<InvalidDataException>(() => StartUp(path, walOptions));
    }

    [TestMethod]
    public async Task FailedTransaction_LeavesNothingInTheLog()
    {
        string path = NewSnapshotPath();
        var walOptions = new WalOptions();

        var (store, _) = StartUp(path, walOptions);
        await using (store)
        {
            await store.AddAsync(new MyDocument("a", "A"), Axis(0));

            await Assert.ThrowsAsync<InvalidOperationException>(async () =>
                await store.ApplyTransactionAsync(batch =>
                {
                    batch.Add(new MyDocument("b", "B"), Axis(1));
                    throw new InvalidOperationException("business rule failed");
                }));

            // Readers still see the previous generation.
            Assert.AreEqual(1, store.Count);
        }

        var (reopened, _) = StartUp(path, walOptions);
        await using (reopened)
        {
            Assert.AreEqual(1, reopened.Count);
        }
    }

    [TestMethod]
    public async Task ConcurrentReaders_AreNotBlockedByWriters()
    {
        string path = NewSnapshotPath();
        var (store, _) = StartUp(path, new WalOptions { DurabilityMode = WalDurabilityMode.Interval });

        await using (store)
        {
            await store.AddAsync(new MyDocument("seed", "Seed"), Axis(0));

            using var cts = new CancellationTokenSource();
            int searches = 0;

            var readerStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            Task reader = Task.Run(() =>
            {
                while (!cts.IsCancellationRequested)
                {
                    Assert.IsNotEmpty(store.Search(Axis(0), k: 1));
                    Interlocked.Increment(ref searches);
                    readerStarted.TrySetResult();
                }
            });

            // Make sure the reader is running before the writes start.
            await readerStarted.Task.WaitAsync(TimeSpan.FromSeconds(10));

            for (int i = 0; i < 20; i++)
            {
                await store.AddAsync(new MyDocument($"d{i}", "D"), Axis(i % Dimensions));
            }

            await cts.CancelAsync();
            await reader;

            Assert.IsGreaterThan(0, searches);
            Assert.AreEqual(21, store.Count);
        }
    }
}
