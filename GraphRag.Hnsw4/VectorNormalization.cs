using System;
using System.Collections.Generic;
using System.Numerics;
using System.Text;

namespace GraphRag.Hnsw4;

/// <summary>
/// The normalization operation should also use SIMD
/// </summary>
public static class VectorNormalization
{
    /// <summary>
    /// Returns a new unit-length vector.
    /// </summary>
    public static float[] Normalize(
        ReadOnlySpan<float> source)
    {
        if (source.IsEmpty)
        {
            throw new ArgumentException(
                "The vector must not be empty.",
                nameof(source));
        }

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        Vector<float> squaredMagnitudeAccumulator =
            Vector<float>.Zero;

        if (Vector.IsHardwareAccelerated)
        {
            int lastVectorizedIndex =
                source.Length -
                (source.Length % vectorWidth);

            for (; index < lastVectorizedIndex; index += vectorWidth)
            {
                var current = new Vector<float>(
                    source.Slice(index, vectorWidth));

                squaredMagnitudeAccumulator +=
                    current * current;
            }
        }

        double squaredMagnitude =
            Vector.Sum(squaredMagnitudeAccumulator);

        for (; index < source.Length; index++)
        {
            double value = source[index];
            squaredMagnitude += value * value;
        }

        if (!double.IsFinite(squaredMagnitude) ||
            squaredMagnitude <= 0)
        {
            throw new ArgumentException(
                "The vector must have a finite, nonzero magnitude.",
                nameof(source));
        }

        float inverseMagnitude =
            (float)(1.0 / Math.Sqrt(squaredMagnitude));

        var normalized = new float[source.Length];

        index = 0;

        if (Vector.IsHardwareAccelerated)
        {
            int lastVectorizedIndex =
                source.Length -
                (source.Length % vectorWidth);

            var scale =
                new Vector<float>(inverseMagnitude);

            for (; index < lastVectorizedIndex; index += vectorWidth)
            {
                var current = new Vector<float>(
                    source.Slice(index, vectorWidth));

                (current * scale).CopyTo(
                    normalized.AsSpan(
                        index,
                        vectorWidth));
            }
        }

        for (; index < source.Length; index++)
        {
            normalized[index] =
                source[index] * inverseMagnitude;
        }

        return normalized;
    }

    /// <summary>
    /// Normalizes an existing vector in place.
    /// </summary>
    public static void NormalizeInPlace(Span<float> vector)
    {
        float[] normalized = Normalize(vector);
        normalized.CopyTo(vector);
    }
}
