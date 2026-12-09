using GraphRag.Hnsw4.Interfaces;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Text;

namespace GraphRag.Hnsw4.Distances;

public sealed class CosineDistanceWithVector : IDistanceMetric
{
    public string PersistentId => "cosine-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        Vector<float> dotAccumulator =
            Vector<float>.Zero;

        Vector<float> leftMagnitudeAccumulator =
            Vector<float>.Zero;

        Vector<float> rightMagnitudeAccumulator =
            Vector<float>.Zero;

        if (Vector.IsHardwareAccelerated)
        {
            int lastVectorizedIndex =
                left.Length - (left.Length % vectorWidth);

            for (; index < lastVectorizedIndex; index += vectorWidth)
            {
                var leftVector = new Vector<float>(
                    left.Slice(index, vectorWidth));

                var rightVector = new Vector<float>(
                    right.Slice(index, vectorWidth));

                dotAccumulator += leftVector * rightVector;
                leftMagnitudeAccumulator += leftVector * leftVector;
                rightMagnitudeAccumulator += rightVector * rightVector;
            }
        }

        double dotProduct =
            Vector.Sum(dotAccumulator);

        double leftMagnitudeSquared =
            Vector.Sum(leftMagnitudeAccumulator);

        double rightMagnitudeSquared =
            Vector.Sum(rightMagnitudeAccumulator);

        // Scalar tail.
        for (; index < left.Length; index++)
        {
            double leftValue = left[index];
            double rightValue = right[index];

            dotProduct += leftValue * rightValue;
            leftMagnitudeSquared += leftValue * leftValue;
            rightMagnitudeSquared += rightValue * rightValue;
        }

        if (leftMagnitudeSquared <= 0 ||
            rightMagnitudeSquared <= 0)
        {
            throw new ArgumentException(
                "Cosine distance is undefined for zero vectors.");
        }

        double denominator = Math.Sqrt(leftMagnitudeSquared * rightMagnitudeSquared);

        double similarity = dotProduct / denominator;

        // Floating-point accumulation may produce a value slightly outside
        // the mathematically valid range.
        similarity = Math.Clamp(similarity, -1.0, 1.0);

        return (float)(1.0 - similarity);
    }
}
