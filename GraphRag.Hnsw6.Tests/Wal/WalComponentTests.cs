using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.VectorPreprocessors;
using GraphRag.Hnsw6.Wal;

namespace GraphRag.Hnsw6.Tests.Wal;

[TestClass]
public sealed class WalComponentTests
{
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

    private string NewDirectory()
    {
        string directory = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        _tempDirectories.Add(directory);
        return directory;
    }

    private static HnswWriteAheadLog Open(
        string directory,
        out List<WalRecord> committed,
        WalOptions? options = null) =>
        HnswWriteAheadLog.Open(directory, options ?? new WalOptions(), new HnswLoadLimits(), out committed);

    // ---- WalRecord ----

    [TestMethod]
    public void WalRecord_Add_ComputesPayloadLength()
    {
        var record = WalRecord.Add(3, [1, 2, 3], [1f, 2f]);

        Assert.AreEqual(WalOperation.Add, record.Operation);
        Assert.AreEqual(3, record.NodeId);
        Assert.AreEqual(4 + 3 + 4 + 2 * 4, record.PayloadLength);
    }

    [TestMethod]
    public void WalRecord_DeleteRestoreCommit_HaveNoPayload()
    {
        Assert.AreEqual(WalOperation.Delete, WalRecord.Delete(1).Operation);
        Assert.AreEqual(WalOperation.Restore, WalRecord.Restore(2).Operation);
        Assert.AreEqual(WalOperation.Commit, WalRecord.Commit().Operation);
        Assert.AreEqual(0, WalRecord.Delete(1).PayloadLength);
        Assert.AreEqual(0, WalRecord.Restore(2).PayloadLength);
        Assert.AreEqual(0, WalRecord.Commit().PayloadLength);
    }

    [TestMethod]
    public void WalRecord_Add_RejectsNulls()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() => WalRecord.Add(0, null!, []));
        Assert.ThrowsExactly<ArgumentNullException>(() => WalRecord.Add(0, [], null!));
    }

    // ---- WalOptions ----

    [TestMethod]
    public void WalOptions_Defaults_AreValid()
    {
        var options = new WalOptions();

        options.Validate();
        Assert.AreEqual(WalDurabilityMode.Always, options.DurabilityMode);
    }

    [TestMethod]
    public void WalOptions_Validate_RejectsInvalidValues()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new WalOptions { MaximumSegmentBytes = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new WalOptions { CheckpointRecordCount = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new WalOptions { FlushInterval = TimeSpan.FromMilliseconds(-1) }.Validate());
    }

    // ---- HnswWriteAheadLog ----

    [TestMethod]
    public void Open_OnEmptyDirectory_ReturnsNoRecords()
    {
        string directory = NewDirectory();

        using HnswWriteAheadLog wal = Open(directory, out List<WalRecord> committed);

        Assert.IsEmpty(committed);
        Assert.AreEqual(0, wal.RecordsSinceCheckpoint);
        Assert.AreEqual(1UL, wal.NextLsn);
    }

    [TestMethod]
    public void Append_ThenReopen_ReturnsCommittedRecordsInOrder()
    {
        string directory = NewDirectory();

        using (HnswWriteAheadLog wal = Open(directory, out _))
        {
            wal.Append([WalRecord.Add(0, [9, 8], [1f, 2f, 3f]), WalRecord.Delete(0)]);
            wal.Append([WalRecord.Restore(0)]);
            Assert.AreEqual(3, wal.RecordsSinceCheckpoint);
        }

        using HnswWriteAheadLog reopened = Open(directory, out List<WalRecord> committed);

        Assert.HasCount(3, committed);
        Assert.AreEqual(WalOperation.Add, committed[0].Operation);
        CollectionAssert.AreEqual(new byte[] { 9, 8 }, committed[0].EncodedValue);
        CollectionAssert.AreEqual(new[] { 1f, 2f, 3f }, committed[0].Vector);
        Assert.AreEqual(WalOperation.Delete, committed[1].Operation);
        Assert.AreEqual(WalOperation.Restore, committed[2].Operation);
        Assert.IsTrue(reopened.NextLsn > 1UL);
    }

    [TestMethod]
    public void Append_EmptyBatch_IsIgnored()
    {
        string directory = NewDirectory();

        using HnswWriteAheadLog wal = Open(directory, out _);
        ulong before = wal.NextLsn;

        wal.Append([]);

        Assert.AreEqual(before, wal.NextLsn);
        Assert.AreEqual(0, wal.RecordsSinceCheckpoint);
    }

    [TestMethod]
    public void Append_AfterDispose_Throws()
    {
        string directory = NewDirectory();
        HnswWriteAheadLog wal = Open(directory, out _);
        wal.Dispose();

        Assert.Throws<ObjectDisposedException>(() => wal.Append([WalRecord.Delete(0)]));
    }

    [TestMethod]
    public void Dispose_IsIdempotent()
    {
        string directory = NewDirectory();
        HnswWriteAheadLog wal = Open(directory, out _);

        wal.Dispose();
        wal.Dispose();
    }

    [TestMethod]
    public void Checkpoint_ResetsCounterAndDropsOldRecords()
    {
        string directory = NewDirectory();

        using (HnswWriteAheadLog wal = Open(directory, out _))
        {
            wal.Append([WalRecord.Delete(1), WalRecord.Delete(2)]);
            wal.Checkpoint();
            Assert.AreEqual(0, wal.RecordsSinceCheckpoint);
        }

        using HnswWriteAheadLog reopened = Open(directory, out List<WalRecord> committed);

        Assert.IsEmpty(committed);
    }

    [TestMethod]
    public void Open_DiscardsTruncatedTail()
    {
        string directory = NewDirectory();

        using (HnswWriteAheadLog wal = Open(directory, out _))
        {
            wal.Append([WalRecord.Delete(1)]);
            wal.Append([WalRecord.Delete(2)]);
        }

        string segment = Directory.GetFiles(directory, "wal-*.log").Single();
        using (var stream = new FileStream(segment, FileMode.Open, FileAccess.Write))
        {
            // truncate the last record, leaving only the first one intact
            stream.SetLength(stream.Length - 3);
        }

        using HnswWriteAheadLog reopened = Open(directory, out List<WalRecord> committed);

        Assert.HasCount(1, committed);
        Assert.AreEqual(1, committed[0].NodeId);
    }

    [TestMethod]
    public void Open_WithInvalidHeader_Throws()
    {
        string directory = NewDirectory();

        using (HnswWriteAheadLog wal = Open(directory, out _))
        {
            wal.Append([WalRecord.Delete(1)]);
        }

        string segment = Directory.GetFiles(directory, "wal-*.log").Single();
        byte[] data = File.ReadAllBytes(segment);
        data[0] ^= 0xFF;
        File.WriteAllBytes(segment, data);

        Assert.Throws<InvalidDataException>(() => Open(directory, out _));
    }

    [TestMethod]
    public void Open_WithInvalidOptions_Throws()
    {
        string directory = NewDirectory();

        Assert.Throws<ArgumentOutOfRangeException>(
            () => Open(directory, out _, new WalOptions { CheckpointRecordCount = 0 }));
    }

    [TestMethod]
    public void Append_RotatesSegments_WhenMaximumSizeIsReached()
    {
        string directory = NewDirectory();
        var options = new WalOptions { MaximumSegmentBytes = 64 };

        using (HnswWriteAheadLog wal = Open(directory, out _, options))
        {
            for (int i = 0; i < 10; i++)
            {
                wal.Append([WalRecord.Delete(i)]);
            }
        }

        Assert.IsGreaterThan(1, Directory.GetFiles(directory, "wal-*.log").Length);

        using HnswWriteAheadLog reopened = Open(directory, out List<WalRecord> committed, options);

        CollectionAssert.AreEqual(
            Enumerable.Range(0, 10).ToArray(),
            committed.Select(r => r.NodeId).ToArray());
    }

    [TestMethod]
    public void IntervalMode_RoundTrips()
    {
        string directory = NewDirectory();
        var options = new WalOptions
        {
            DurabilityMode = WalDurabilityMode.Interval,
            FlushInterval = TimeSpan.FromMilliseconds(10)
        };

        using (HnswWriteAheadLog wal = Open(directory, out _, options))
        {
            wal.Append([WalRecord.Delete(7)]);
        }

        using HnswWriteAheadLog reopened = Open(directory, out List<WalRecord> committed, options);

        Assert.HasCount(1, committed);
        Assert.AreEqual(7, committed[0].NodeId);
    }

    // ---- HnswMutationBatch ----

    private static HnswMutationBatch<MyDocument> NewBatch(out HnswIndex<MyDocument> index)
    {
        index = new HnswIndex<MyDocument>(
            dimensions: 3,
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            options: new HnswOptions { M = 16, EfConstruction = 200, DefaultEfSearch = 100, RandomSeed = 42 },
            vectorPreprocessor: UnitLengthVectorPreprocessor.Instance);

        var codec = new JsonValueCodec<MyDocument>(ApplicationJsonContext.Default.MyDocument);
        return new HnswMutationBatch<MyDocument>(index, codec);
    }

    [TestMethod]
    public void MutationBatch_Add_AppliesAndRecordsRawVector()
    {
        HnswMutationBatch<MyDocument> batch = NewBatch(out HnswIndex<MyDocument> index);
        using (index)
        {
            float[] vector = [3f, 0f, 0f];

            int id = batch.Add(new MyDocument("a", "A"), vector);

            Assert.AreEqual(1, index.ActiveCount);
            Assert.HasCount(1, batch.Records);
            Assert.AreEqual(WalOperation.Add, batch.Records[0].Operation);
            Assert.AreEqual(id, batch.Records[0].NodeId);
            CollectionAssert.AreEqual(vector, batch.Records[0].Vector);
        }
    }

    [TestMethod]
    public void MutationBatch_DeleteAndRestore_RecordOnlyEffectiveChanges()
    {
        HnswMutationBatch<MyDocument> batch = NewBatch(out HnswIndex<MyDocument> index);
        using (index)
        {
            int id = batch.Add(new MyDocument("a", "A"), [1f, 0f, 0f]);

            Assert.IsTrue(batch.Delete(id));
            Assert.IsFalse(batch.Delete(id));
            Assert.IsTrue(batch.Restore(id));
            Assert.IsFalse(batch.Restore(id));

            CollectionAssert.AreEqual(
                new[] { WalOperation.Add, WalOperation.Delete, WalOperation.Restore },
                batch.Records.Select(r => r.Operation).ToArray());
        }
    }
}
