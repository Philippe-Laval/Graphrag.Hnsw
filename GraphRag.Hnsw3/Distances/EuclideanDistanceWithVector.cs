using GraphRag.Hnsw3.Interfaces;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Text;

namespace GraphRag.Hnsw3.Distances;

public sealed class EuclideanDistanceWithVector : IDistanceMetric
{
    public string PersistentId => "euclidean-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        // Accumulate each SIMD lane separately.
        Vector<float> squaredDifferenceSum = Vector<float>.Zero;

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

                Vector<float> difference =
                    leftVector - rightVector;

                squaredDifferenceSum +=
                    difference * difference;
            }
        }

        // Vector.Sum performs the horizontal lane reduction.
        double squaredDistance =
            Vector.Sum(squaredDifferenceSum);

        // Process dimensions that do not fill an entire SIMD vector.
        for (; index < left.Length; index++)
        {
            double difference = left[index] - right[index];
            squaredDistance += difference * difference;
        }

        return (float)Math.Sqrt(squaredDistance);
    }
}
