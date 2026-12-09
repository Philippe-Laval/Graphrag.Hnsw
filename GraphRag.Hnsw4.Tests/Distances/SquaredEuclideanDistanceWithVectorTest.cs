using GraphRag.Hnsw4.Distances;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw4.Tests.Distances;

[TestClass]
public sealed class SquaredEuclideanDistanceWithVectorTest
{
    [TestMethod]
    public void TestSquaredEuclideanDistance()
    {
        var distanceMetric = new SquaredEuclideanDistanceWithVector();
        float[] vectorA = new float[] { 1.0f, 2.0f, 3.0f };
        float[] vectorB = new float[] { 4.0f, 5.0f, 6.0f };
        float distance = distanceMetric.Distance(vectorA, vectorB);
        Console.WriteLine($"Squared Euclidean Distance: {distance}");

        // (3^2) + (3^2) + (3^2) = 27
        Assert.AreEqual(27f, distance, 1e-4f);
    }

    [TestMethod]
    public void PersistentId_IsStable()
    {
        Assert.AreEqual(
            "squared-euclidean-v1",
            new SquaredEuclideanDistanceWithVector().PersistentId);
    }

    [TestMethod]
    public void Distance_IdenticalVectors_ReturnsZero()
    {
        var metric = new SquaredEuclideanDistanceWithVector();

        Assert.AreEqual(0f, metric.Distance([1f, 2f, 3f], [1f, 2f, 3f]), 1e-6f);
    }

    [TestMethod]
    [DataRow(1)]
    [DataRow(3)]
    [DataRow(8)]
    [DataRow(17)]
    [DataRow(64)]
    [DataRow(131)]
    public void Distance_IsSquareOfEuclideanDistance(int dimensions)
    {
        var random = new Random(2468);
        var a = new float[dimensions];
        var b = new float[dimensions];

        for (int i = 0; i < dimensions; i++)
        {
            a[i] = (float)(random.NextDouble() * 2 - 1);
            b[i] = (float)(random.NextDouble() * 2 - 1);
        }

        float euclidean = new EuclideanDistance().Distance(a, b);
        float squared = new SquaredEuclideanDistanceWithVector().Distance(a, b);

        Assert.AreEqual(euclidean * euclidean, squared, 1e-3f);
    }

    [TestMethod]
    public void Distance_DifferentLengths_Throws()
    {
        var metric = new SquaredEuclideanDistanceWithVector();

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = metric.Distance([1f], [1f, 2f]);
        });
    }
}
