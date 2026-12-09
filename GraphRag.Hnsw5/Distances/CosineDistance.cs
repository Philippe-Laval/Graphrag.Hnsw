using GraphRag.Hnsw5.Interfaces;

namespace GraphRag.Hnsw5.Distances;

public sealed class CosineDistance : IDistanceMetric
{
    public string PersistentId => "cosine-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                "Vectors must have the same dimensionality.");
        }

        double dotProduct = 0;
        double leftMagnitudeSquared = 0;
        double rightMagnitudeSquared = 0;

        for (int i = 0; i < left.Length; i++)
        {
            double leftValue = left[i];
            double rightValue = right[i];

            dotProduct += leftValue * rightValue;
            leftMagnitudeSquared += leftValue * leftValue;
            rightMagnitudeSquared += rightValue * rightValue;
        }

        if (leftMagnitudeSquared == 0 ||
            rightMagnitudeSquared == 0)
        {
            throw new ArgumentException(
                "Cosine distance is undefined for zero vectors.");
        }

        double similarity = dotProduct /
            Math.Sqrt(leftMagnitudeSquared * rightMagnitudeSquared);

        similarity = Math.Clamp(similarity, -1.0, 1.0);

        return (float)(1.0 - similarity);
    }
}

