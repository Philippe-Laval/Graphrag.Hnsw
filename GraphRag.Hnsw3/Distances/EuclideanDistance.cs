using GraphRag.Hnsw3.Interfaces;

namespace GraphRag.Hnsw3.Distances;

public sealed class EuclideanDistance : IDistanceMetric
{
    public string PersistentId => "euclidean-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        double squaredDistance = 0;

        for (int i = 0; i < left.Length; i++)
        {
            double difference = left[i] - right[i];
            squaredDistance += difference * difference;
        }

        return (float)Math.Sqrt(squaredDistance);
    }
}

