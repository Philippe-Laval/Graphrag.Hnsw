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
