using GraphRag.Hnsw5.Distances;

namespace GraphRag.Hnsw5.Tests.Distances;

[TestClass]
public sealed class EuclideanDistanceTest
{
    private const float Tolerance = 1e-5f;

    [TestMethod]
    public void PersistentId_IsStable()
    {
        Assert.AreEqual("euclidean-v1", new EuclideanDistance().PersistentId);
    }

    [TestMethod]
    public void Distance_IdenticalVectors_ReturnsZero()
    {
        var metric = new EuclideanDistance();

        Assert.AreEqual(0f, metric.Distance([1f, 2f, 3f], [1f, 2f, 3f]), Tolerance);
    }

    [TestMethod]
    public void Distance_KnownVectors_ReturnsExpectedValue()
    {
        var metric = new EuclideanDistance();

        // 3-4-5 triangle.
        Assert.AreEqual(5f, metric.Distance([0f, 0f], [3f, 4f]), Tolerance);
    }

    [TestMethod]
    public void Distance_IsSymmetric()
    {
        var metric = new EuclideanDistance();
        float[] a = [1f, -2f, 3f];
        float[] b = [4f, 5f, -6f];

        Assert.AreEqual(metric.Distance(a, b), metric.Distance(b, a), Tolerance);
    }

    [TestMethod]
    public void Distance_DifferentLengths_Throws()
    {
        var metric = new EuclideanDistance();

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = metric.Distance([1f], [1f, 2f]);
        });
    }
}
