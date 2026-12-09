using GraphRag.Hnsw6.Distances;

namespace GraphRag.Hnsw6.Tests.Distances;

[TestClass]
public sealed class CosineDistanceWithVectorTest
{
    private const float Tolerance = 1e-4f;

    [TestMethod]
    public void PersistentId_MatchesScalarImplementation()
    {
        Assert.AreEqual(
            new CosineDistance().PersistentId,
            new CosineDistanceWithVector().PersistentId);
    }

    [TestMethod]
    public void Distance_IdenticalVectors_ReturnsZero()
    {
        var metric = new CosineDistanceWithVector();

        float distance = metric.Distance([1f, 2f, 3f], [1f, 2f, 3f]);

        Assert.AreEqual(0f, distance, Tolerance);
    }

    [TestMethod]
    public void Distance_OrthogonalVectors_ReturnsOne()
    {
        var metric = new CosineDistanceWithVector();

        float distance = metric.Distance([1f, 0f], [0f, 1f]);

        Assert.AreEqual(1f, distance, Tolerance);
    }

    [TestMethod]
    public void Distance_OppositeVectors_ReturnsTwo()
    {
        var metric = new CosineDistanceWithVector();

        float distance = metric.Distance([1f, 0f], [-1f, 0f]);

        Assert.AreEqual(2f, distance, Tolerance);
    }

    [TestMethod]
    [DataRow(1)]
    [DataRow(3)]
    [DataRow(8)]
    [DataRow(17)]
    [DataRow(64)]
    [DataRow(131)]
    public void Distance_MatchesScalarImplementation(int dimensions)
    {
        // Lengths around SIMD widths exercise both the vectorized loop and the scalar tail.
        var random = new Random(1234);
        float[] a = CreateRandomVector(random, dimensions);
        float[] b = CreateRandomVector(random, dimensions);

        float expected = new CosineDistance().Distance(a, b);
        float actual = new CosineDistanceWithVector().Distance(a, b);

        Assert.AreEqual(expected, actual, Tolerance);
    }

    [TestMethod]
    public void Distance_DifferentLengths_Throws()
    {
        var metric = new CosineDistanceWithVector();

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = metric.Distance([1f, 2f], [1f, 2f, 3f]);
        });
    }

    [TestMethod]
    public void Distance_ZeroVector_Throws()
    {
        var metric = new CosineDistanceWithVector();

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = metric.Distance([0f, 0f, 0f], [1f, 2f, 3f]);
        });
    }

    private static float[] CreateRandomVector(Random random, int dimensions)
    {
        var vector = new float[dimensions];

        for (int i = 0; i < dimensions; i++)
        {
            vector[i] = (float)(random.NextDouble() * 2 - 1);
        }

        return vector;
    }
}
