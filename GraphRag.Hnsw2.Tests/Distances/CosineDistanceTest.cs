using GraphRag.Hnsw2.Distances;

namespace GraphRag.Hnsw2.Tests.Distances;

[TestClass]
public sealed class CosineDistanceTest
{
    private const float Tolerance = 1e-5f;

    [TestMethod]
    public void PersistentId_IsStable()
    {
        Assert.AreEqual("cosine-v1", new CosineDistance().PersistentId);
    }

    [TestMethod]
    public void Distance_IdenticalVectors_ReturnsZero()
    {
        var metric = new CosineDistance();

        float distance = metric.Distance([1f, 2f, 3f], [1f, 2f, 3f]);

        Assert.AreEqual(0f, distance, Tolerance);
    }

    [TestMethod]
    public void Distance_ParallelVectorsWithDifferentMagnitude_ReturnsZero()
    {
        var metric = new CosineDistance();

        float distance = metric.Distance([1f, 2f, 3f], [2f, 4f, 6f]);

        Assert.AreEqual(0f, distance, Tolerance);
    }

    [TestMethod]
    public void Distance_OrthogonalVectors_ReturnsOne()
    {
        var metric = new CosineDistance();

        float distance = metric.Distance([1f, 0f], [0f, 1f]);

        Assert.AreEqual(1f, distance, Tolerance);
    }

    [TestMethod]
    public void Distance_OppositeVectors_ReturnsTwo()
    {
        var metric = new CosineDistance();

        float distance = metric.Distance([1f, 0f], [-1f, 0f]);

        Assert.AreEqual(2f, distance, Tolerance);
    }

    [TestMethod]
    public void Distance_IsSymmetric()
    {
        var metric = new CosineDistance();
        float[] a = [1f, 2f, 3f];
        float[] b = [3f, -1f, 0.5f];

        Assert.AreEqual(metric.Distance(a, b), metric.Distance(b, a), Tolerance);
    }

    [TestMethod]
    public void Distance_DifferentLengths_Throws()
    {
        var metric = new CosineDistance();

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = metric.Distance([1f, 2f], [1f, 2f, 3f]);
        });
    }

    [TestMethod]
    public void Distance_ZeroVector_Throws()
    {
        var metric = new CosineDistance();

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = metric.Distance([0f, 0f], [1f, 2f]);
        });
    }
}
