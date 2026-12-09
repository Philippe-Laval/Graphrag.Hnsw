using GraphRag.Hnsw.Interfaces;

namespace GraphRag.Hnsw.Distances;

public sealed class EuclideanDistance : IDistanceMetric
{
    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        EnsureEqualLength(left, right);

        double squaredDistance = 0;

        for (int i = 0; i < left.Length; i++)
        {
            double difference = left[i] - right[i];
            squaredDistance += difference * difference;
        }

        return (float)Math.Sqrt(squaredDistance);
    }

    private static void EnsureEqualLength(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                "Vectors must have the same dimensionality.");
        }
    }
}

