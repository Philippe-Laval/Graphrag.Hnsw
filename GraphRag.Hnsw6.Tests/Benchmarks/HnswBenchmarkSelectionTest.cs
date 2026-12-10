using GraphRag.Hnsw6.Benchmarks;

namespace GraphRag.Hnsw6.Tests.Benchmarks;

[TestClass]
public sealed class HnswBenchmarkSelectionTest
{
    [TestMethod]
    public void SelectFastest_NullResults_Throws()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() => HnswBenchmarkSelection.SelectFastest(null!, 0.9));
    }

    [TestMethod]
    [DataRow(-0.1, null)]
    [DataRow(1.1, null)]
    [DataRow(0.9, -0.1)]
    [DataRow(0.9, 1.1)]
    public void SelectFastest_InvalidRecall_Throws(double mean, double? worst)
    {
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            HnswBenchmarkSelection.SelectFastest([], mean, worst));
    }

    [TestMethod]
    public void SelectFastest_EmptyResults_ReturnsNull()
    {
        Assert.IsNull(HnswBenchmarkSelection.SelectFastest([], 0.9));
    }

    [TestMethod]
    public void SelectFastest_NoConfigurationMeetsRecall_ReturnsNull()
    {
        var results = new[] { ModelsTest.CreateResult(meanRecall: 0.5) };

        Assert.IsNull(HnswBenchmarkSelection.SelectFastest(results, 0.95));
    }

    [TestMethod]
    public void SelectFastest_PicksLowestP95AmongQualifying()
    {
        var slow = ModelsTest.CreateResult(efSearch: 200, meanRecall: 0.99, p95: 5.0);
        var fast = ModelsTest.CreateResult(efSearch: 50, meanRecall: 0.96, p95: 1.0);
        var fastButInaccurate = ModelsTest.CreateResult(efSearch: 10, meanRecall: 0.60, p95: 0.1);

        var selected = HnswBenchmarkSelection.SelectFastest([slow, fast, fastButInaccurate], 0.95);

        Assert.AreSame(fast, selected);
    }

    [TestMethod]
    public void SelectFastest_WorstCaseRecall_FiltersResults()
    {
        var weakMinimum = ModelsTest.CreateResult(efSearch: 20, meanRecall: 0.97, minRecall: 0.5, p95: 1.0);
        var strongMinimum = ModelsTest.CreateResult(efSearch: 80, meanRecall: 0.97, minRecall: 0.9, p95: 2.0);

        var selected = HnswBenchmarkSelection.SelectFastest([weakMinimum, strongMinimum], 0.95, 0.8);

        Assert.AreSame(strongMinimum, selected);
    }

    [TestMethod]
    public void SelectFastest_WithoutWorstCaseRecall_IgnoresMinimumRecall()
    {
        var weakMinimum = ModelsTest.CreateResult(minRecall: 0.0, p95: 1.0);

        Assert.AreSame(weakMinimum, HnswBenchmarkSelection.SelectFastest([weakMinimum], 0.9));
    }

    [TestMethod]
    public void SelectFastest_TiesOnP95_UseMeanThenMemory()
    {
        var higherMean = ModelsTest.CreateResult(efSearch: 1, p95: 1.0, mean: 0.9, bytes: 10);
        var lowerMean = ModelsTest.CreateResult(efSearch: 2, p95: 1.0, mean: 0.5, bytes: 999);
        var lowerMemory = ModelsTest.CreateResult(efSearch: 3, p95: 1.0, mean: 0.5, bytes: 100);

        Assert.AreSame(lowerMemory, HnswBenchmarkSelection.SelectFastest([higherMean, lowerMean, lowerMemory], 0.9));
    }

    [TestMethod]
    public void SelectFastest_BoundaryRecallIsInclusive()
    {
        var result = ModelsTest.CreateResult(meanRecall: 0.95, minRecall: 0.8);

        Assert.AreSame(result, HnswBenchmarkSelection.SelectFastest([result], 0.95, 0.8));
    }
}
