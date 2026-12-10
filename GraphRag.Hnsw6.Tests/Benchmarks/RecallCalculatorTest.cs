using GraphRag.Hnsw6.Benchmarks;

namespace GraphRag.Hnsw6.Tests.Benchmarks;

[TestClass]
public sealed class RecallCalculatorTest
{
    private static ExactSearchResult[] Exact(params int[] ids) =>
        ids.Select((id, i) => new ExactSearchResult(id, i * 0.1f)).ToArray();

    private static HnswSearchResult<BenchmarkDocument>[] Approx(params int[] ids) =>
        ids.Select((id, i) => new HnswSearchResult<BenchmarkDocument>(id, new BenchmarkDocument(id), i * 0.1f)).ToArray();

    [TestMethod]
    public void RecallAtK_NullArguments_Throw()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() => RecallCalculator.RecallAtK(null!, Approx(1), 1));
        Assert.ThrowsExactly<ArgumentNullException>(() => RecallCalculator.RecallAtK(Exact(1), null!, 1));
    }

    [TestMethod]
    [DataRow(0)]
    [DataRow(-1)]
    public void RecallAtK_InvalidK_Throws(int k)
    {
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => RecallCalculator.RecallAtK(Exact(1), Approx(1), k));
    }

    [TestMethod]
    public void RecallAtK_AllFound_ReturnsOne()
    {
        Assert.AreEqual(1.0, RecallCalculator.RecallAtK(Exact(1, 2, 3), Approx(1, 2, 3), 3));
    }

    [TestMethod]
    public void RecallAtK_OrderDoesNotMatter()
    {
        Assert.AreEqual(1.0, RecallCalculator.RecallAtK(Exact(1, 2, 3), Approx(3, 1, 2), 3));
    }

    [TestMethod]
    public void RecallAtK_NoneFound_ReturnsZero()
    {
        Assert.AreEqual(0.0, RecallCalculator.RecallAtK(Exact(1, 2, 3), Approx(7, 8, 9), 3));
    }

    [TestMethod]
    public void RecallAtK_PartialMatch_ReturnsFraction()
    {
        Assert.AreEqual(0.5, RecallCalculator.RecallAtK(Exact(1, 2, 3, 4), Approx(1, 2, 8, 9), 4));
    }

    [TestMethod]
    public void RecallAtK_NoExactResults_ReturnsOne()
    {
        Assert.AreEqual(1.0, RecallCalculator.RecallAtK(Exact(), Approx(1, 2), 5));
    }

    [TestMethod]
    public void RecallAtK_FewerApproximateResults_LowersRecall()
    {
        Assert.AreEqual(0.5, RecallCalculator.RecallAtK(Exact(1, 2), Approx(1), 2));
    }

    [TestMethod]
    public void RecallAtK_OnlyFirstKResultsAreEvaluated()
    {
        // Exact id 3 and approximate id 3 are beyond the cutoff of 2.
        Assert.AreEqual(0.5, RecallCalculator.RecallAtK(Exact(1, 2, 3), Approx(1, 9, 3), 2));
    }

    [TestMethod]
    public void RecallAtK_KLargerThanExactCount_UsesExactCountAsDenominator()
    {
        Assert.AreEqual(1.0, RecallCalculator.RecallAtK(Exact(1, 2), Approx(1, 2, 3, 4), 10));
    }
}
