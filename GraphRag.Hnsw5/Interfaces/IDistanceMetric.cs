namespace GraphRag.Hnsw5.Interfaces;

/// <summary>
/// A distance function must return a finite, nonnegative value.
/// Smaller values indicate greater similarity.
/// </summary>
public interface IDistanceMetric
{
    /// <summary>
    /// Stable identifier stored in persisted indexes.
    /// Changing this value makes old indexes incompatible.
    /// </summary>
    string PersistentId { get; }

    /// <summary>
    /// Calculates a nonnegative distance. Smaller values indicate
    /// greater similarity.
    /// </summary>
    float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right);
}