using GraphRag.Hnsw6.Benchmarks;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests.Benchmarks;

[TestClass]
public sealed class BenchmarkGroundTruthTest
{
    private static ExactVectorIndex CreateIndex() =>
        new(
            [[1f, 0f], [0f, 1f], [-1f, 0f]],
            new NormalizedCosineDistanceWithVector(),
            UnitLengthVectorPreprocessor.Instance);

    [TestMethod]
    public void Create_InvalidArguments_Throw()
    {
        var index = CreateIndex();

        Assert.ThrowsExactly<ArgumentNullException>(() => BenchmarkGroundTruth.Create(null!, [[1f, 0f]], 1));
        Assert.ThrowsExactly<ArgumentNullException>(() => BenchmarkGroundTruth.Create(index, null!, 1));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => BenchmarkGroundTruth.Create(index, [[1f, 0f]], 0));
    }

    [TestMethod]
    public void Create_NullQuery_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() =>
            BenchmarkGroundTruth.Create(CreateIndex(), new float[][] { [1f, 0f], null! }, 1));
    }

    [TestMethod]
    public void Create_NoQueries_ReturnsEmpty()
    {
        Assert.IsEmpty(BenchmarkGroundTruth.Create(CreateIndex(), [], 1));
    }

    [TestMethod]
    public void Create_ComputesExactResultsPerQuery()
    {
        var queries = new[] { new[] { 1f, 0f }, new[] { 0f, 1f } };

        var truth = BenchmarkGroundTruth.Create(CreateIndex(), queries, 2);

        Assert.HasCount(2, truth);
        Assert.AreEqual(0, truth[0].ExactResults[0].VectorId);
        Assert.AreEqual(1, truth[1].ExactResults[0].VectorId);
        Assert.HasCount(2, truth[0].ExactResults);
    }

    [TestMethod]
    public void Create_CopiesQueryVectors()
    {
        var query = new[] { 1f, 0f };

        var truth = BenchmarkGroundTruth.Create(CreateIndex(), [query], 1);

        Assert.AreNotSame(query, truth[0].Vector);
        CollectionAssert.AreEqual(query, truth[0].Vector);

        query[0] = 99f;
        Assert.AreEqual(1f, truth[0].Vector[0]);
    }
}
