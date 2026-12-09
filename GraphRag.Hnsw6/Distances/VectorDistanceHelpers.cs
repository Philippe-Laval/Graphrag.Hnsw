using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Distances;

internal static class VectorDistanceHelpers
{
    public static void ValidateEqualLength(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                $"Vectors must have the same dimensionality. " +
                $"Left: {left.Length}, right: {right.Length}.");
        }
    }
}
