namespace GraphRag.Hnsw2;

public sealed record HnswOptions
{
    /// <summary>
    /// Maximum number of outgoing connections on upper layers.
    /// Layer zero permits 2 × M connections.
    /// </summary>
    public int M { get; init; } = 16;

    /// <summary>
    /// Candidate-list size used while constructing the graph.
    /// </summary>
    public int EfConstruction { get; init; } = 200;

    /// <summary>
    /// Default candidate-list size for searches.
    /// </summary>
    public int DefaultEfSearch { get; init; } = 64;

    /// <summary>
    /// Defensive maximum for randomly generated hierarchy levels.
    /// </summary>
    public int MaximumLevel { get; init; } = 32;

    /// <summary>
    /// Seed used for deterministic graph construction.
    /// </summary>
    public int RandomSeed { get; init; } = 42;

    internal void Validate()
    {
        if (M < 2)
        {
            throw new ArgumentOutOfRangeException(
                nameof(M),
                M,
                "M must be at least 2.");
        }

        if (EfConstruction < M)
        {
            throw new ArgumentOutOfRangeException(
                nameof(EfConstruction),
                EfConstruction,
                "EfConstruction must be greater than or equal to M.");
        }

        if (DefaultEfSearch <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(DefaultEfSearch),
                DefaultEfSearch,
                "DefaultEfSearch must be positive.");
        }

        if (MaximumLevel < 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(MaximumLevel),
                MaximumLevel,
                "MaximumLevel must be positive.");
        }

        _ = checked(M * 2);
    }
}

