namespace GraphRag.Hnsw.Interfaces;

/// <summary>
/// A distance function must return a finite, nonnegative value.
/// Smaller values indicate greater similarity.
/// </summary>
public interface IDistanceMetric
{
    float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right);
}

