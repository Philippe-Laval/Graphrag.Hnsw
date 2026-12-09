using GraphRag.Hnsw4.Interfaces;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Text;

namespace GraphRag.Hnsw4.Distances;

public sealed class NormalizedCosineDistanceWithVector : IDistanceMetric
{
    public string PersistentId => "normalized-cosine-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        Vector<float> dotAccumulator =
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
            }
        }

        double dotProduct = Vector.Sum(dotAccumulator);

        for (; index < left.Length; index++)
        {
            dotProduct += (double)left[index] * right[index];
        }

        double similarity = Math.Clamp(dotProduct, -1.0, 1.0);

        return (float)(1.0 - similarity);
    }
}
