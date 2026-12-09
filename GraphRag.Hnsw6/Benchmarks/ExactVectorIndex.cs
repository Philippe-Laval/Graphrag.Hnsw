using GraphRag.Hnsw6.Interfaces;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Brute-force complexity is O(N × dimensions) for every query.
/// That is intentionally expensive because it serves as the ground truth.
/// </summary>
public sealed class ExactVectorIndex
{
    private readonly float[][] _vectors;
    private readonly IDistanceMetric _distanceMetric;
    private readonly IVectorPreprocessor _vectorPreprocessor;
    private readonly int _dimensions;

    public ExactVectorIndex(
        IReadOnlyList<float[]> vectors,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        ArgumentNullException.ThrowIfNull(distanceMetric);
        ArgumentNullException.ThrowIfNull(vectorPreprocessor);

        if (vectors.Count == 0)
        {
            throw new ArgumentException(
                "At least one vector is required.",
                nameof(vectors));
        }

        _dimensions = vectors[0].Length;

        if (_dimensions == 0)
        {
            throw new ArgumentException(
                "Vectors must not be empty.",
                nameof(vectors));
        }

        _distanceMetric = distanceMetric;
        _vectorPreprocessor = vectorPreprocessor;
        _vectors = new float[vectors.Count][];

        for (int i = 0; i < vectors.Count; i++)
        {
            float[] source = vectors[i];

            ArgumentNullException.ThrowIfNull(source);

            if (source.Length != _dimensions)
            {
                throw new ArgumentException(
                    $"Vector {i} has {source.Length} dimensions; " +
                    $"{_dimensions} were expected.",
                    nameof(vectors));
            }

            float[] prepared = source.ToArray();
            ValidateFinite(prepared);

            _vectorPreprocessor.Process(prepared);
            ValidateFinite(prepared);

            _vectors[i] = prepared;
        }
    }

    public int Count => _vectors.Length;

    public IReadOnlyList<ExactSearchResult> Search(
        ReadOnlySpan<float> query,
        int k)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

        if (query.Length != _dimensions)
        {
            throw new ArgumentException(
                $"Expected {_dimensions} dimensions, " +
                $"but received {query.Length}.",
                nameof(query));
        }

        float[] preparedQuery = query.ToArray();

        ValidateFinite(preparedQuery);
        _vectorPreprocessor.Process(preparedQuery);
        ValidateFinite(preparedQuery);

        int resultCount = Math.Min(k, _vectors.Length);

        // Negative distance makes the farthest retained neighbor appear
        // first, allowing it to be removed when a better vector is found.
        var nearest = new PriorityQueue<ExactSearchResult, float>(
            resultCount);

        for (int vectorId = 0;
             vectorId < _vectors.Length;
             vectorId++)
        {
            float distance = _distanceMetric.Distance(
                preparedQuery,
                _vectors[vectorId]);

            var candidate = new ExactSearchResult(
                vectorId,
                distance);

            if (nearest.Count < resultCount)
            {
                nearest.Enqueue(candidate, -distance);
                continue;
            }

            nearest.TryPeek(
                out _,
                out float negativeWorstDistance);

            float worstDistance = -negativeWorstDistance;

            if (distance >= worstDistance)
            {
                continue;
            }

            nearest.Dequeue();
            nearest.Enqueue(candidate, -distance);
        }

        var results =
            new ExactSearchResult[nearest.Count];

        int index = results.Length - 1;

        while (nearest.TryDequeue(
                   out ExactSearchResult result,
                   out _))
        {
            results[index--] = result;
        }

        Array.Sort(
            results,
            static (left, right) =>
            {
                int comparison =
                    left.Distance.CompareTo(right.Distance);

                return comparison != 0
                    ? comparison
                    : left.VectorId.CompareTo(right.VectorId);
            });

        return results;
    }

    private static void ValidateFinite(
        ReadOnlySpan<float> vector)
    {
        for (int i = 0; i < vector.Length; i++)
        {
            if (!float.IsFinite(vector[i]))
            {
                throw new ArgumentException(
                    $"Vector component {i} is not finite.");
            }
        }
    }
}
