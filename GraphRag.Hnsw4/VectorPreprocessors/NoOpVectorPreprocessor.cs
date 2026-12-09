using GraphRag.Hnsw4.Interfaces;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw4.VectorPreprocessors;

public sealed class NoOpVectorPreprocessor : IVectorPreprocessor
{
    public static NoOpVectorPreprocessor Instance { get; } = new();

    public string PersistentId => "none-v1";

    private NoOpVectorPreprocessor()
    {
    }

    /// <summary>
    /// Processes the input vector. 
    /// In this implementation, no operation is performed on the vector.
    /// </summary>
    /// <param name="vector">The vector to be processed.</param>
    public void Process(Span<float> vector)
    {
        // No operation performed on the vector
    }
}
