using GraphRag.Hnsw6.Distances;

namespace GraphRag.Hnsw6.Tests.Distances;

[TestClass]
public sealed class NormalizedCosineDistanceWithVectorTest
{
    private const float Tolerance = 1e-4f;

    [TestMethod]
    public void PersistentId_IsStable()
    {
        Assert.AreEqual(
            "normalized-cosine-v1",
            new NormalizedCosineDistanceWithVector().PersistentId);
    }

    [TestMethod]
    public void Distance_IdenticalUnitVectors_ReturnsZero()
    {
        var metric = new NormalizedCosineDistanceWithVector();

        Assert.AreEqual(0f, metric.Distance([1f, 0f, 0f], [1f, 0f, 0f]), Tolerance);
    }

    [TestMethod]
    public void Distance_OrthogonalUnitVectors_ReturnsOne()
    {
        var metric = new NormalizedCosineDistanceWithVector();

        Assert.AreEqual(1f, metric.Distance([1f, 0f], [0f, 1f]), Tolerance);
    }

    [TestMethod]
    public void Distance_OppositeUnitVectors_ReturnsTwo()
    {
        var metric = new NormalizedCosineDistanceWithVector();

        Assert.AreEqual(2f, metric.Distance([1f, 0f], [-1f, 0f]), Tolerance);
    }

    [TestMethod]
    [DataRow(2)]
    [DataRow(3)]
    [DataRow(8)]
    [DataRow(17)]
    [DataRow(64)]
    [DataRow(131)]
    public void Distance_MatchesCosineDistanceForNormalizedVectors(int dimensions)
    {
        var random = new Random(9876);
        float[] a = CreateUnitVector(random, dimensions);
        float[] b = CreateUnitVector(random, dimensions);

        float expected = new CosineDistance().Distance(a, b);
        float actual = new NormalizedCosineDistanceWithVector().Distance(a, b);

        Assert.AreEqual(expected, actual, Tolerance);
    }

    [TestMethod]
    public void Distance_DifferentLengths_Throws()
    {
        var metric = new NormalizedCosineDistanceWithVector();

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = metric.Distance([1f, 0f], [1f, 0f, 0f]);
        });
    }

    private static float[] CreateUnitVector(Random random, int dimensions)
    {
        var vector = new float[dimensions];
        double magnitudeSquared = 0;

        for (int i = 0; i < dimensions; i++)
        {
            vector[i] = (float)(random.NextDouble() * 2 - 1);
            magnitudeSquared += (double)vector[i] * vector[i];
        }

        float magnitude = (float)Math.Sqrt(magnitudeSquared);

        for (int i = 0; i < dimensions; i++)
        {
            vector[i] /= magnitude;
        }

        return vector;
    }
}
