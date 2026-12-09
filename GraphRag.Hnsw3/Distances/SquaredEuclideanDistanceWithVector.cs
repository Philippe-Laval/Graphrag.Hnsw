using GraphRag.Hnsw3.Interfaces;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Text;

namespace GraphRag.Hnsw3.Distances;

/// <summary>
/// You can avoid the square root when only relative ordering matters. 
/// HNSW only compares distances, and square root is monotonic for nonnegative values.
/// 
/// For HNSW, SquaredEuclideanDistance is generally preferable because it produces 
/// the same ranking as Euclidean distance without calling Math.Sqrt for every comparison.
/// </summary>
public sealed class SquaredEuclideanDistanceWithVector : IDistanceMetric
{
    public string PersistentId => "squared-euclidean-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        Vector<float> accumulator = Vector<float>.Zero;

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

                accumulator += difference * difference;
            }
        }

        double squaredDistance = Vector.Sum(accumulator);

        for (; index < left.Length; index++)
        {
            double difference = left[index] - right[index];
            squaredDistance += difference * difference;
        }

        return (float)squaredDistance;
    }
}
