using GraphRag.Hnsw3.Interfaces;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw3.VectorPreprocessors;

public sealed class UnitLengthVectorPreprocessor : IVectorPreprocessor
{
    public static UnitLengthVectorPreprocessor Instance { get; } = new();

    private UnitLengthVectorPreprocessor()
    {
    }

    /// <summary>
    /// Processes the vector by normalizing it to unit length in place.
    /// </summary>
    /// <param name="vector">The vector to be normalized.</param>
    public void Process(Span<float> vector)
    {
        VectorNormalization.NormalizeInPlace(vector);
    }
}
