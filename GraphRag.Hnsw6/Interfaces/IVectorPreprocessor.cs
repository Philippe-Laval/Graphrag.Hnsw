using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Interfaces;

/// <summary>
/// A good design is to make vector preprocessing explicit rather than testing the metric type inside the index
/// </summary>
public interface IVectorPreprocessor
{
    // The preprocessor must match after loading.
    // Persist its stable identifier alongside the distance metric,
    // particularly for normalized cosine vectors
    string PersistentId { get; }

    void Process(Span<float> vector);
}

