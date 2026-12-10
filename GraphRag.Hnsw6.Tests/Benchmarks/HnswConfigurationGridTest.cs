using GraphRag.Hnsw6.Benchmarks;

namespace GraphRag.Hnsw6.Tests.Benchmarks;

[TestClass]
public sealed class HnswConfigurationGridTest
{
    [TestMethod]
    public void Create_NullArguments_Throw()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() => HnswConfigurationGrid.Create(null!, [1], [1]));
        Assert.ThrowsExactly<ArgumentNullException>(() => HnswConfigurationGrid.Create([1], null!, [1]));
        Assert.ThrowsExactly<ArgumentNullException>(() => HnswConfigurationGrid.Create([1], [1], null!));
    }

    [TestMethod]
    public void Create_ReturnsCartesianProduct()
    {
        var grid = HnswConfigurationGrid.Create([8, 16], [100, 200], [20, 40, 80]);

        Assert.HasCount(12, grid);
        Assert.AreEqual(12, grid.Distinct().Count());
    }

    [TestMethod]
    public void Create_SkipsEfConstructionSmallerThanM()
    {
        var grid = HnswConfigurationGrid.Create([8, 32], [16, 64], [10]);

        Assert.IsFalse(grid.Any(c => c.EfConstruction < c.M));
        CollectionAssert.AreEqual(
            new[]
            {
                new HnswBenchmarkConfiguration(8, 16, 10),
                new HnswBenchmarkConfiguration(8, 64, 10),
                new HnswBenchmarkConfiguration(32, 64, 10)
            },
            grid.ToArray());
    }

    [TestMethod]
    public void Create_AllowsEfConstructionEqualToM()
    {
        var grid = HnswConfigurationGrid.Create([16], [16], [10]);

        Assert.HasCount(1, grid);
    }

    [TestMethod]
    public void Create_DeduplicatesAndSortsInputs()
    {
        var grid = HnswConfigurationGrid.Create([16, 8, 16], [200, 100, 200], [40, 20, 40]);

        Assert.HasCount(8, grid);
        Assert.AreEqual(new HnswBenchmarkConfiguration(8, 100, 20), grid[0]);
        Assert.AreEqual(new HnswBenchmarkConfiguration(8, 100, 40), grid[1]);
        Assert.AreEqual(new HnswBenchmarkConfiguration(16, 200, 40), grid[^1]);
    }

    [TestMethod]
    public void Create_EmptyInput_ReturnsEmpty()
    {
        Assert.IsEmpty(HnswConfigurationGrid.Create([], [100], [20]));
        Assert.IsEmpty(HnswConfigurationGrid.Create([8], [], [20]));
        Assert.IsEmpty(HnswConfigurationGrid.Create([8], [100], []));
    }

    [TestMethod]
    public void Create_AllEfConstructionTooSmall_ReturnsEmpty()
    {
        Assert.IsEmpty(HnswConfigurationGrid.Create([32], [8, 16], [20]));
    }
}
