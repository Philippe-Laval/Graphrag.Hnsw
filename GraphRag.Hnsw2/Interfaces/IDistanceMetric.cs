namespace GraphRag.Hnsw2.Interfaces;

/// <summary>
/// A distance function must return a finite, nonnegative value.
/// Smaller values indicate greater similarity.
/// </summary>
public interface IDistanceMetric
{
    /// <summary>
    /// Stable identifier written into persisted indexes.
    /// Changing this value makes old indexes incompatible.
    /// </summary>
    string PersistentId { get; }

    float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right);
}