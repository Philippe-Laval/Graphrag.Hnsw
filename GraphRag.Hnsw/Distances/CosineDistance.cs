using GraphRag.Hnsw.Interfaces;

namespace GraphRag.Hnsw.Distances;

public sealed class CosineDistance : IDistanceMetric
{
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

        if (leftMagnitudeSquared == 0 || rightMagnitudeSquared == 0)
        {
            throw new ArgumentException(
                "Cosine distance is undefined for zero vectors.");
        }

        double similarity = dotProduct /
            Math.Sqrt(leftMagnitudeSquared * rightMagnitudeSquared);

        // Protect against minor floating-point overshoot.
        similarity = Math.Clamp(similarity, -1.0, 1.0);

        return (float)(1.0 - similarity);
    }
}

