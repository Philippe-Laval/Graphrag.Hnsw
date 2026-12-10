using GraphRag.Hnsw6.Benchmarks;
using System.Globalization;

namespace GraphRag.Hnsw6.Tests.Benchmarks;

[TestClass]
public sealed class HnswBenchmarkCsvTest
{
    private readonly List<string> _files = [];

    [TestCleanup]
    public void Cleanup()
    {
        foreach (string file in _files)
        {
            File.Delete(file);
        }
    }

    private string NewPath()
    {
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".csv");
        _files.Add(path);

        return path;
    }

    [TestMethod]
    public void Write_InvalidPath_Throws()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() => HnswBenchmarkCsv.Write(null!, []));
        Assert.ThrowsExactly<ArgumentException>(() => HnswBenchmarkCsv.Write(" ", []));
    }

    [TestMethod]
    public void Write_NullResults_Throws()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() => HnswBenchmarkCsv.Write(NewPath(), null!));
    }

    [TestMethod]
    public void Write_NoResults_WritesOnlyHeader()
    {
        string path = NewPath();

        HnswBenchmarkCsv.Write(path, []);

        string[] lines = File.ReadAllLines(path);
        Assert.HasCount(1, lines);
        Assert.StartsWith("M,EfConstruction,EfSearch,DatasetSize,QueryCount,K,", lines[0]);
        Assert.EndsWith("ApproximateManagedBytes", lines[0]);
    }

    [TestMethod]
    public void Write_WritesOneRowPerResultWithMatchingColumnCount()
    {
        string path = NewPath();

        HnswBenchmarkCsv.Write(path, [ModelsTest.CreateResult(), ModelsTest.CreateResult(m: 8, efSearch: 20)]);

        string[] lines = File.ReadAllLines(path);
        Assert.HasCount(3, lines);

        int columns = lines[0].Split(',').Length;
        Assert.AreEqual(15, columns);
        Assert.AreEqual(columns, lines[1].Split(',').Length);
        Assert.AreEqual(columns, lines[2].Split(',').Length);
    }

    [TestMethod]
    public void Write_RowContainsValuesInOrder()
    {
        string path = NewPath();

        HnswBenchmarkCsv.Write(path, [ModelsTest.CreateResult(m: 24, efConstruction: 400, efSearch: 120, bytes: 4242)]);

        string[] fields = File.ReadAllLines(path)[1].Split(',');

        Assert.AreEqual("24", fields[0]);
        Assert.AreEqual("400", fields[1]);
        Assert.AreEqual("120", fields[2]);
        Assert.AreEqual("1000", fields[3]);
        Assert.AreEqual("100", fields[4]);
        Assert.AreEqual("10", fields[5]);
        Assert.AreEqual(0.97, double.Parse(fields[6], CultureInfo.InvariantCulture));
        Assert.AreEqual(1.5, double.Parse(fields[13], CultureInfo.InvariantCulture));
        Assert.AreEqual("4242", fields[14]);
    }

    [TestMethod]
    public void Write_UsesInvariantCulture()
    {
        string path = NewPath();
        CultureInfo previous = CultureInfo.CurrentCulture;

        try
        {
            CultureInfo.CurrentCulture = new CultureInfo("fr-FR");
            HnswBenchmarkCsv.Write(path, [ModelsTest.CreateResult()]);
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }

        string row = File.ReadAllLines(path)[1];

        // A French culture would emit decimal commas and break the column layout.
        Assert.AreEqual(15, row.Split(',').Length);
        Assert.AreEqual(0.97, double.Parse(row.Split(",")[6], CultureInfo.InvariantCulture), 1e-9);
    }

    [TestMethod]
    public void Write_NoByteOrderMark_AndOverwritesExistingFile()
    {
        string path = NewPath();
        File.WriteAllText(path, "old content that must disappear");

        HnswBenchmarkCsv.Write(path, []);

        byte[] bytes = File.ReadAllBytes(path);
        Assert.AreEqual((byte)'M', bytes[0]);
        Assert.DoesNotContain("old content", File.ReadAllText(path));
    }
}
