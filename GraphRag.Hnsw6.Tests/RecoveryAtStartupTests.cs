using GraphRag.Hnsw6.Wal;

namespace GraphRag.Hnsw6.Tests;

[TestClass]
public sealed class RecoveryAtStartupTests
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
        Directory.CreateDirectory(directory);
        _tempDirectories.Add(directory);
        return directory;
    }

    [TestMethod]
    public void ResolveSnapshotPath_PrimaryExists_ReturnsPrimaryAndKeepsBackup()
    {
        string directory = NewDirectory();
        string primary = Path.Combine(directory, "index.hnsw");
        string backup = Path.Combine(directory, ".index.hnsw.backup");
        File.WriteAllText(primary, "primary");
        File.WriteAllText(backup, "backup");

        string resolved = RecoveryAtStartup.ResolveSnapshotPath(primary);

        Assert.AreEqual(Path.GetFullPath(primary), resolved);
        Assert.AreEqual("primary", File.ReadAllText(primary));
        Assert.IsTrue(File.Exists(backup));
    }

    [TestMethod]
    public void ResolveSnapshotPath_PrimaryMissingBackupExists_RestoresBackup()
    {
        string directory = NewDirectory();
        string primary = Path.Combine(directory, "index.hnsw");
        string backup = Path.Combine(directory, ".index.hnsw.backup");
        File.WriteAllText(backup, "backup");

        string resolved = RecoveryAtStartup.ResolveSnapshotPath(primary);

        Assert.AreEqual(Path.GetFullPath(primary), resolved);
        Assert.IsTrue(File.Exists(primary));
        Assert.AreEqual("backup", File.ReadAllText(primary));
        Assert.IsFalse(File.Exists(backup));
    }

    [TestMethod]
    public void ResolveSnapshotPath_NothingExists_ReturnsFullPathWithoutCreatingFiles()
    {
        string directory = NewDirectory();
        string primary = Path.Combine(directory, "index.hnsw");

        string resolved = RecoveryAtStartup.ResolveSnapshotPath(primary);

        Assert.AreEqual(Path.GetFullPath(primary), resolved);
        Assert.IsFalse(File.Exists(primary));
        Assert.IsEmpty(Directory.GetFiles(directory));
    }

    [TestMethod]
    public void ResolveSnapshotPath_RelativePath_ReturnsAbsolutePath()
    {
        string resolved = RecoveryAtStartup.ResolveSnapshotPath(
            Path.Combine("nonexistent-" + Guid.NewGuid().ToString("N"), "index.hnsw"));

        Assert.IsTrue(Path.IsPathFullyQualified(resolved));
    }

    [TestMethod]
    public void ResolveSnapshotPath_WithoutWal_OnlyResolvesSnapshot()
    {
        string directory = NewDirectory();
        string primary = Path.Combine(directory, "index.hnsw");

        WalRecoveryResult result = RecoveryAtStartup.ResolveSnapshotPath(primary, walOptions: null);

        Assert.AreEqual(Path.GetFullPath(primary), result.SnapshotPath);
        Assert.AreEqual(0, result.CommittedRecords);
        Assert.IsFalse(result.TailWasTruncated);
        Assert.IsFalse(Directory.Exists(primary + ".wal"));
    }

    [TestMethod]
    public void ResolveSnapshotPath_WithWal_RestoresBackupAndCountsRecords()
    {
        string directory = NewDirectory();
        string primary = Path.Combine(directory, "index.hnsw");
        File.WriteAllText(Path.Combine(directory, ".index.hnsw.backup"), "backup");

        using (var wal = GraphRag.Hnsw6.Wal.HnswWriteAheadLog.Open(
            primary + ".wal", new WalOptions(), new HnswLoadLimits(), out _))
        {
            wal.Append([GraphRag.Hnsw6.Wal.WalRecord.Delete(1), GraphRag.Hnsw6.Wal.WalRecord.Delete(2)]);
        }

        WalRecoveryResult result = RecoveryAtStartup.ResolveSnapshotPath(primary, new WalOptions());

        Assert.IsTrue(File.Exists(primary));
        Assert.AreEqual(2, result.CommittedRecords);
        Assert.IsFalse(result.TailWasTruncated);
    }

    [TestMethod]
    public void ResolveSnapshotPath_WithWal_TruncatesTornTail()
    {
        string directory = NewDirectory();
        string primary = Path.Combine(directory, "index.hnsw");

        using (var wal = GraphRag.Hnsw6.Wal.HnswWriteAheadLog.Open(
            primary + ".wal", new WalOptions(), new HnswLoadLimits(), out _))
        {
            wal.Append([GraphRag.Hnsw6.Wal.WalRecord.Delete(1)]);
            wal.Append([GraphRag.Hnsw6.Wal.WalRecord.Delete(2)]);
        }

        string segment = Directory.GetFiles(primary + ".wal", "wal-*.log").Single();
        using (var stream = new FileStream(segment, FileMode.Open, FileAccess.Write))
        {
            stream.SetLength(stream.Length - 3);
        }

        WalRecoveryResult result = RecoveryAtStartup.ResolveSnapshotPath(primary, new WalOptions());

        Assert.AreEqual(1, result.CommittedRecords);
        Assert.IsTrue(result.TailWasTruncated);
    }

    [TestMethod]
    public void ResolveSnapshotPath_WithWal_FailsOnMidLogCorruption()
    {
        string directory = NewDirectory();
        string primary = Path.Combine(directory, "index.hnsw");

        using (var wal = GraphRag.Hnsw6.Wal.HnswWriteAheadLog.Open(
            primary + ".wal", new WalOptions(), new HnswLoadLimits(), out _))
        {
            wal.Append([GraphRag.Hnsw6.Wal.WalRecord.Delete(1)]);
            wal.Append([GraphRag.Hnsw6.Wal.WalRecord.Delete(2)]);
            wal.Append([GraphRag.Hnsw6.Wal.WalRecord.Delete(3)]);
        }

        string segment = Directory.GetFiles(primary + ".wal", "wal-*.log").Single();
        byte[] data = File.ReadAllBytes(segment);
        data[28 + 12] ^= 0xFF; // inside the first record, valid records follow
        File.WriteAllBytes(segment, data);

        Assert.Throws<InvalidDataException>(
            () => RecoveryAtStartup.ResolveSnapshotPath(primary, new WalOptions()));
    }

    [TestMethod]
    public void ResolveSnapshotPath_NullOrEmpty_Throws()
    {
        Assert.Throws<ArgumentNullException>(() => RecoveryAtStartup.ResolveSnapshotPath(null!));
        Assert.Throws<ArgumentException>(() => RecoveryAtStartup.ResolveSnapshotPath(""));
    }

    [TestMethod]
    public void ResolveSnapshotPath_RootPath_ThrowsArgumentException()
    {
        string root = Path.GetPathRoot(Path.GetTempPath())!;

        Assert.Throws<ArgumentException>(() => RecoveryAtStartup.ResolveSnapshotPath(root));
    }
}
