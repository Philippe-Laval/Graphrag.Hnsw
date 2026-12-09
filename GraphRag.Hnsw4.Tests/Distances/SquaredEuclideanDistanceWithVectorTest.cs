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
    }
}
