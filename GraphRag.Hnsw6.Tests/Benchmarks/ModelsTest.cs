using GraphRag.Hnsw6.Benchmarks;

namespace GraphRag.Hnsw6.Tests.Benchmarks;

[TestClass]
public sealed class ModelsTest
{
    public static HnswBenchmarkResult CreateResult(
        int m = 16,
        int efConstruction = 200,
        int efSearch = 50,
        double meanRecall = 0.97,
        double minRecall = 0.85,
        double p95 = 2.0,
        double mean = 1.0,
        long bytes = 1000) =>
        new(
            new HnswBenchmarkConfiguration(m, efConstruction, efSearch),
            DatasetSize: 1000,
            QueryCount: 100,
            K: 10,
            MeanRecall: meanRecall,
            MinimumRecall: minRecall,
            MedianLatencyMilliseconds: 0.5,
            P95LatencyMilliseconds: p95,
            P99LatencyMilliseconds: 3.0,
            MeanLatencyMilliseconds: mean,
            QueriesPerSecond: 1234.5,
            ConstructionTime: TimeSpan.FromSeconds(1.5),
            ApproximateManagedBytes: bytes);

    [TestMethod]
    public void BenchmarkDocument_HasValueEquality()
    {
        Assert.AreEqual(new BenchmarkDocument(3), new BenchmarkDocument(3));
        Assert.AreNotEqual(new BenchmarkDocument(3), new BenchmarkDocument(4));
        Assert.AreEqual(3, new BenchmarkDocument(3).VectorId);
    }

    [TestMethod]
    public void ExactSearchResult_HasValueEquality()
    {
        Assert.AreEqual(new ExactSearchResult(1, 0.5f), new ExactSearchResult(1, 0.5f));
        Assert.AreNotEqual(new ExactSearchResult(1, 0.5f), new ExactSearchResult(1, 0.6f));
    }

    [TestMethod]
    public void BenchmarkQuery_ExposesVectorAndResults()
    {
        var results = new[] { new ExactSearchResult(1, 0f) };
        var query = new BenchmarkQuery([1f, 2f], results);

        CollectionAssert.AreEqual(new[] { 1f, 2f }, query.Vector);
        Assert.HasCount(1, query.ExactResults);
    }

    [TestMethod]
    public void Configuration_ToString_ListsParameters()
    {
        Assert.AreEqual(
            "M=16, efConstruction=200, efSearch=50",
            new HnswBenchmarkConfiguration(16, 200, 50).ToString());
    }

    [TestMethod]
    public void Configuration_HasValueEquality()
    {
        Assert.AreEqual(new HnswBenchmarkConfiguration(8, 100, 20), new HnswBenchmarkConfiguration(8, 100, 20));
        Assert.AreNotEqual(new HnswBenchmarkConfiguration(8, 100, 20), new HnswBenchmarkConfiguration(8, 100, 40));
    }

    [TestMethod]
    public void Result_ToString_ContainsKeyMetrics()
    {
        string text = CreateResult().ToString();

        StringAssert.Contains(text, "M=16, efConstruction=200, efSearch=50");
        StringAssert.Contains(text, "recall=");
        StringAssert.Contains(text, "minRecall=");
        StringAssert.Contains(text, "p50=");
        StringAssert.Contains(text, "p95=");
        StringAssert.Contains(text, "p99=");
        StringAssert.Contains(text, "QPS=");
        StringAssert.Contains(text, "build=");
    }

    [TestMethod]
    public void Result_ExposesAllValues()
    {
        HnswBenchmarkResult result = CreateResult();

        Assert.AreEqual(1000, result.DatasetSize);
        Assert.AreEqual(100, result.QueryCount);
        Assert.AreEqual(10, result.K);
        Assert.AreEqual(TimeSpan.FromSeconds(1.5), result.ConstructionTime);
        Assert.AreEqual(1234.5, result.QueriesPerSecond);
    }
}
