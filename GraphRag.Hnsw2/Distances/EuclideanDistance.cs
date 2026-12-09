using GraphRag.Hnsw2.Interfaces;

namespace GraphRag.Hnsw2.Distances;

public sealed class EuclideanDistance : IDistanceMetric
{
    public string PersistentId => "euclidean-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                "Vectors must have the same dimensionality.");
        }

        double squaredDistance = 0;

        for (int i = 0; i < left.Length; i++)
        {
            double difference = left[i] - right[i];
            squaredDistance += difference * difference;
        }

        return (float)Math.Sqrt(squaredDistance);
    }
}

