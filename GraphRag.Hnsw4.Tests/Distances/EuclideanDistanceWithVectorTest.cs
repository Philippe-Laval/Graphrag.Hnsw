using GraphRag.Hnsw4.Distances;

namespace GraphRag.Hnsw4.Tests.Distances;

[TestClass]
public sealed class EuclideanDistanceWithVectorTest
{
    private const float Tolerance = 1e-4f;

    [TestMethod]
    public void PersistentId_MatchesScalarImplementation()
    {
        Assert.AreEqual(
            new EuclideanDistance().PersistentId,
            new EuclideanDistanceWithVector().PersistentId);
    }

    [TestMethod]
    public void Distance_IdenticalVectors_ReturnsZero()
    {
        var metric = new EuclideanDistanceWithVector();

        Assert.AreEqual(0f, metric.Distance([1f, 2f, 3f], [1f, 2f, 3f]), Tolerance);
    }

    [TestMethod]
    public void Distance_KnownVectors_ReturnsExpectedValue()
    {
        var metric = new EuclideanDistanceWithVector();

        Assert.AreEqual(5f, metric.Distance([0f, 0f], [3f, 4f]), Tolerance);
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
        var random = new Random(4321);
        float[] a = CreateRandomVector(random, dimensions);
        float[] b = CreateRandomVector(random, dimensions);

        float expected = new EuclideanDistance().Distance(a, b);
        float actual = new EuclideanDistanceWithVector().Distance(a, b);

        Assert.AreEqual(expected, actual, Tolerance);
    }

    [TestMethod]
    public void Distance_DifferentLengths_Throws()
    {
        var metric = new EuclideanDistanceWithVector();

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = metric.Distance([1f], [1f, 2f]);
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
