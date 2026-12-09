using GraphRag.Hnsw6.Interfaces;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.VectorPreprocessors;

public sealed class UnitLengthVectorPreprocessor : IVectorPreprocessor
{
    public static UnitLengthVectorPreprocessor Instance { get; } = new();

    public string PersistentId => "unit-length-v1";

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
