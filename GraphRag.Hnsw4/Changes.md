# Improvement could be  "SIMD-accelerated distance calculations, using System.Numerics.Vector<T>"

Add `System.Numerics`:

```csharp
using System.Numerics;
```

Then replace the scalar distance implementations with the SIMD-aware versions below. `Vector<float>` automatically uses the widest SIMD implementation available to the runtime and falls back safely when hardware acceleration is unavailable.

```csharp
namespace VectorSearch;

public interface IDistanceMetric
{
    /// <summary>
    /// Stable identifier stored in persisted indexes.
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

internal static class VectorDistanceHelpers
{
    public static void ValidateEqualLength(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                $"Vectors must have the same dimensionality. " +
                $"Left: {left.Length}, right: {right.Length}.");
        }
    }
}
```

## SIMD Euclidean distance

```csharp
public sealed class EuclideanDistance : IDistanceMetric
{
    public string PersistentId => "euclidean-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        // Accumulate each SIMD lane separately.
        Vector<float> squaredDifferenceSum = Vector<float>.Zero;

        if (Vector.IsHardwareAccelerated)
        {
            int lastVectorizedIndex =
                left.Length - (left.Length % vectorWidth);

            for (; index < lastVectorizedIndex; index += vectorWidth)
            {
                var leftVector = new Vector<float>(
                    left.Slice(index, vectorWidth));

                var rightVector = new Vector<float>(
                    right.Slice(index, vectorWidth));

                Vector<float> difference =
                    leftVector - rightVector;

                squaredDifferenceSum +=
                    difference * difference;
            }
        }

        // Vector.Sum performs the horizontal lane reduction.
        double squaredDistance =
            Vector.Sum(squaredDifferenceSum);

        // Process dimensions that do not fill an entire SIMD vector.
        for (; index < left.Length; index++)
        {
            double difference = left[index] - right[index];
            squaredDistance += difference * difference;
        }

        return (float)Math.Sqrt(squaredDistance);
    }
}
```

You can avoid the square root when only relative ordering matters. HNSW only compares distances, and square root is monotonic for nonnegative values.

```csharp
public sealed class SquaredEuclideanDistance : IDistanceMetric
{
    public string PersistentId => "squared-euclidean-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        Vector<float> accumulator = Vector<float>.Zero;

        if (Vector.IsHardwareAccelerated)
        {
            int lastVectorizedIndex =
                left.Length - (left.Length % vectorWidth);

            for (; index < lastVectorizedIndex; index += vectorWidth)
            {
                var leftVector = new Vector<float>(
                    left.Slice(index, vectorWidth));

                var rightVector = new Vector<float>(
                    right.Slice(index, vectorWidth));

                Vector<float> difference =
                    leftVector - rightVector;

                accumulator += difference * difference;
            }
        }

        double squaredDistance = Vector.Sum(accumulator);

        for (; index < left.Length; index++)
        {
            double difference = left[index] - right[index];
            squaredDistance += difference * difference;
        }

        return (float)squaredDistance;
    }
}
```

For HNSW, `SquaredEuclideanDistance` is generally preferable because it produces the same ranking as Euclidean distance without calling `Math.Sqrt` for every comparison.

## SIMD cosine distance

```csharp
public sealed class CosineDistance : IDistanceMetric
{
    public string PersistentId => "cosine-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        Vector<float> dotAccumulator =
            Vector<float>.Zero;

        Vector<float> leftMagnitudeAccumulator =
            Vector<float>.Zero;

        Vector<float> rightMagnitudeAccumulator =
            Vector<float>.Zero;

        if (Vector.IsHardwareAccelerated)
        {
            int lastVectorizedIndex =
                left.Length - (left.Length % vectorWidth);

            for (; index < lastVectorizedIndex; index += vectorWidth)
            {
                var leftVector = new Vector<float>(
                    left.Slice(index, vectorWidth));

                var rightVector = new Vector<float>(
                    right.Slice(index, vectorWidth));

                dotAccumulator +=
                    leftVector * rightVector;

                leftMagnitudeAccumulator +=
                    leftVector * leftVector;

                rightMagnitudeAccumulator +=
                    rightVector * rightVector;
            }
        }

        double dotProduct =
            Vector.Sum(dotAccumulator);

        double leftMagnitudeSquared =
            Vector.Sum(leftMagnitudeAccumulator);

        double rightMagnitudeSquared =
            Vector.Sum(rightMagnitudeAccumulator);

        // Scalar tail.
        for (; index < left.Length; index++)
        {
            double leftValue = left[index];
            double rightValue = right[index];

            dotProduct += leftValue * rightValue;
            leftMagnitudeSquared += leftValue * leftValue;
            rightMagnitudeSquared += rightValue * rightValue;
        }

        if (leftMagnitudeSquared <= 0 ||
            rightMagnitudeSquared <= 0)
        {
            throw new ArgumentException(
                "Cosine distance is undefined for zero vectors.");
        }

        double denominator = Math.Sqrt(
            leftMagnitudeSquared *
            rightMagnitudeSquared);

        double similarity = dotProduct / denominator;

        // Floating-point accumulation may produce a value slightly outside
        // the mathematically valid range.
        similarity = Math.Clamp(similarity, -1.0, 1.0);

        return (float)(1.0 - similarity);
    }
}
```

## Faster cosine distance for normalized vectors

For embedding workloads, normalize each stored vector once during ingestion. Cosine similarity then becomes a simple dot product, avoiding two magnitude calculations and a square root for every distance comparison.

Use a distinct persistence ID because the metric assumes unit-length vectors:

```csharp
public sealed class NormalizedCosineDistance : IDistanceMetric
{
    public string PersistentId =>
        "normalized-cosine-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        VectorDistanceHelpers.ValidateEqualLength(left, right);

        int vectorWidth = Vector<float>.Count;
        int index = 0;

        Vector<float> dotAccumulator =
            Vector<float>.Zero;

        if (Vector.IsHardwareAccelerated)
        {
            int lastVectorizedIndex =
                left.Length - (left.Length % vectorWidth);

            for (; index < lastVectorizedIndex; index += vectorWidth)
            {
                var leftVector = new Vector<float>(
                    left.Slice(index, vectorWidth));

                var rightVector = new Vector<float>(
                    right.Slice(index, vectorWidth));

                dotAccumulator +=
                    leftVector * rightVector;
            }
        }

        double dotProduct =
            Vector.Sum(dotAccumulator);

        for (; index < left.Length; index++)
        {
            dotProduct +=
                (double)left[index] * right[index];
        }

        double similarity =
            Math.Clamp(dotProduct, -1.0, 1.0);

        return (float)(1.0 - similarity);
    }
}
```

The normalization operation should also use SIMD:

```csharp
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
    public static void NormalizeInPlace(
        Span<float> vector)
    {
        float[] normalized = Normalize(vector);
        normalized.CopyTo(vector);
    }
}
```

## Integrating normalized vectors into `HnswIndex<T>`

A good design is to make vector preprocessing explicit rather than testing the metric type inside the index.

Add:

```csharp
public interface IVectorPreprocessor
{
    void Process(Span<float> vector);
}

public sealed class NoOpVectorPreprocessor :
    IVectorPreprocessor
{
    public static NoOpVectorPreprocessor Instance { get; } =
        new();

    private NoOpVectorPreprocessor()
    {
    }

    public void Process(Span<float> vector)
    {
    }
}

public sealed class UnitLengthVectorPreprocessor :
    IVectorPreprocessor
{
    public static UnitLengthVectorPreprocessor Instance { get; } =
        new();

    private UnitLengthVectorPreprocessor()
    {
    }

    public void Process(Span<float> vector)
    {
        VectorNormalization.NormalizeInPlace(vector);
    }
}
```

Add a field to `HnswIndex<T>`:

```csharp
private readonly IVectorPreprocessor _vectorPreprocessor;
```

Extend the constructor:

```csharp
public HnswIndex(
    int dimensions,
    IDistanceMetric distanceMetric,
    HnswOptions? options = null,
    IVectorPreprocessor? vectorPreprocessor = null)
{
    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
    ArgumentNullException.ThrowIfNull(distanceMetric);

    _dimensions = dimensions;
    _distanceMetric = distanceMetric;
    _options = options ?? new HnswOptions();
    _options.Validate();

    _vectorPreprocessor =
        vectorPreprocessor ??
        NoOpVectorPreprocessor.Instance;

    _randomState =
        CreateInitialRandomState(_options.RandomSeed);

    _levelMultiplier =
        1.0 / Math.Log(_options.M);
}
```

In `Add`, preprocess the copied vector:

```csharp
var vectorCopy = vector.ToArray();

ValidateFinite(vectorCopy);
_vectorPreprocessor.Process(vectorCopy);
ValidateFinite(vectorCopy);
```

Queries must be processed in the same way, but they should not mutate caller memory. At the beginning of `Search`, replace direct use of `query` with a copied, processed query:

```csharp
ValidateVector(query);
ValidateFinite(query);

float[] preparedQuery = query.ToArray();

_vectorPreprocessor.Process(preparedQuery);
ValidateFinite(preparedQuery);
```

Then use `preparedQuery` throughout `Search`:

```csharp
entryPoint = GreedySearchLayer(
    preparedQuery,
    entryPoint,
    layer);
```

and:

```csharp
List<NodeDistance> nearest = SearchLayer(
    preparedQuery,
    entryPoint,
    effectiveEfSearch,
    layer: 0,
    includeDeletedResults: false);
```

## Usage

For Euclidean HNSW:

```csharp
using var index = new HnswIndex<string>(
    dimensions: 768,
    distanceMetric: new SquaredEuclideanDistance());
```

For cosine similarity with one-time normalization:

```csharp
using var index = new HnswIndex<string>(
    dimensions: 768,
    distanceMetric: new NormalizedCosineDistance(),
    vectorPreprocessor:
        UnitLengthVectorPreprocessor.Instance);
```

Then add and search normally:

```csharp
index.Add("document-1", embedding);

IReadOnlyList<HnswSearchResult<string>> results =
    index.Search(
        queryEmbedding,
        k: 10,
        efSearch: 100);
```

## Persistence consideration

The preprocessor must match after loading. Persist its stable identifier alongside the distance metric, particularly for normalized cosine vectors. For example:

```csharp
public interface IVectorPreprocessor
{
    string PersistentId { get; }

    void Process(Span<float> vector);
}
```

Implementations:

```csharp
public sealed class NoOpVectorPreprocessor :
    IVectorPreprocessor
{
    public static NoOpVectorPreprocessor Instance { get; } =
        new();

    public string PersistentId => "none-v1";

    private NoOpVectorPreprocessor()
    {
    }

    public void Process(Span<float> vector)
    {
    }
}

public sealed class UnitLengthVectorPreprocessor :
    IVectorPreprocessor
{
    public static UnitLengthVectorPreprocessor Instance { get; } =
        new();

    public string PersistentId => "unit-length-v1";

    private UnitLengthVectorPreprocessor()
    {
    }

    public void Process(Span<float> vector)
    {
        VectorNormalization.NormalizeInPlace(vector);
    }
}
```

Write `_vectorPreprocessor.PersistentId` into the binary header after the metric ID and validate it during loading. Since this changes the persisted layout, increment the persistence version from `2` to `3`.

The highest-impact combination for typical embedding indexes is:

```csharp
new NormalizedCosineDistance()
UnitLengthVectorPreprocessor.Instance
```

That reduces every cosine-distance evaluation to a SIMD dot product plus a subtraction.

## Versioning

Update the persistence format from version `2` to version `3`, write the preprocessor ID immediately after the distance metric ID, and validate it during loading.

## 1. Update the persistence version

Replace:

```csharp
private const uint PersistenceVersion = 2;
private const uint MinimumSupportedPersistenceVersion = 1;
```

with:

```csharp
private const uint PersistenceVersion = 3;
private const uint MinimumSupportedPersistenceVersion = 1;
```

## 2. Add `PersistentId` to the preprocessor interface

```csharp
public interface IVectorPreprocessor
{
    string PersistentId { get; }

    void Process(Span<float> vector);
}
```

Implement it on the existing preprocessors:

```csharp
public sealed class NoOpVectorPreprocessor : IVectorPreprocessor
{
    public static NoOpVectorPreprocessor Instance { get; } = new();

    public string PersistentId => "none-v1";

    private NoOpVectorPreprocessor()
    {
    }

    public void Process(Span<float> vector)
    {
    }
}

public sealed class UnitLengthVectorPreprocessor : IVectorPreprocessor
{
    public static UnitLengthVectorPreprocessor Instance { get; } = new();

    public string PersistentId => "unit-length-v1";

    private UnitLengthVectorPreprocessor()
    {
    }

    public void Process(Span<float> vector)
    {
        VectorNormalization.NormalizeInPlace(vector);
    }
}
```

## 3. Write the preprocessor ID in `Save`

Find this section:

```csharp
writer.WriteString(_distanceMetric.PersistentId);

writer.WriteInt32(_dimensions);
```

Change it to:

```csharp
writer.WriteString(_distanceMetric.PersistentId);
writer.WriteString(_vectorPreprocessor.PersistentId);

writer.WriteInt32(_dimensions);
```

The relevant part of `Save` should now look like this:

```csharp
writer.WriteBytes(PersistenceMagic);
writer.WriteUInt32(PersistenceVersion);
writer.WriteUInt32(PersistenceFlags);

writer.WriteString(_distanceMetric.PersistentId);
writer.WriteString(_vectorPreprocessor.PersistentId);

writer.WriteInt32(_dimensions);
writer.WriteInt32(_options.M);
writer.WriteInt32(_options.EfConstruction);
writer.WriteInt32(_options.DefaultEfSearch);
writer.WriteInt32(_options.MaximumLevel);
writer.WriteInt32(_options.RandomSeed);
```

## 4. Update the `Load` signatures

Add an `IVectorPreprocessor` parameter to the stream overload:

```csharp
public static HnswIndex<T> Load(
    Stream source,
    IDistanceMetric distanceMetric,
    IVectorPreprocessor vectorPreprocessor,
    IHnswValueCodec<T> valueCodec,
    HnswLoadLimits? limits = null,
    bool leaveOpen = false)
```

Add validation near the beginning:

```csharp
ArgumentNullException.ThrowIfNull(source);
ArgumentNullException.ThrowIfNull(distanceMetric);
ArgumentNullException.ThrowIfNull(vectorPreprocessor);
ArgumentNullException.ThrowIfNull(valueCodec);
```

Update the file-path overload too:

```csharp
public static HnswIndex<T> Load(
    string path,
    IDistanceMetric distanceMetric,
    IVectorPreprocessor vectorPreprocessor,
    IHnswValueCodec<T> valueCodec,
    HnswLoadLimits? limits = null)
```

And pass it through:

```csharp
return Load(
    stream,
    distanceMetric,
    vectorPreprocessor,
    valueCodec,
    limits,
    leaveOpen: false);
```

## 5. Read and validate the preprocessor ID

Version 1 and version 2 files do not contain a preprocessor ID. Treat them as using `"none-v1"`.

Find the distance metric validation:

```csharp
string persistedMetricId = reader.ReadString(
    limits.MaximumMetricIdBytes);

if (!string.Equals(
        persistedMetricId,
        distanceMetric.PersistentId,
        StringComparison.Ordinal))
{
    throw new InvalidDataException(
        $"The index uses distance metric " +
        $"'{persistedMetricId}', but " +
        $"'{distanceMetric.PersistentId}' was provided.");
}
```

Add this immediately afterward:

```csharp
string persistedPreprocessorId = version >= 3
    ? reader.ReadString(limits.MaximumPreprocessorIdBytes)
    : NoOpVectorPreprocessor.Instance.PersistentId;

if (!string.Equals(
        persistedPreprocessorId,
        vectorPreprocessor.PersistentId,
        StringComparison.Ordinal))
{
    throw new InvalidDataException(
        $"The index uses vector preprocessor " +
        $"'{persistedPreprocessorId}', but " +
        $"'{vectorPreprocessor.PersistentId}' was provided.");
}
```

Using a version check is essential. Reading a string unconditionally would misinterpret the `dimensions` field in version 1 and version 2 files as a string length.

## 6. Add a load limit for the identifier

Update `HnswLoadLimits`:

```csharp
public sealed record HnswLoadLimits
{
    public int MaximumNodes { get; init; } = 10_000_000;

    public int MaximumDimensions { get; init; } = 65_536;

    public int MaximumValueBytes { get; init; } =
        16 * 1024 * 1024;

    public int MaximumMetricIdBytes { get; init; } = 1_024;

    public int MaximumPreprocessorIdBytes { get; init; } = 1_024;

    public int MaximumConnectionsPerLayer { get; init; } =
        1_000_000;

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            MaximumNodes);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            MaximumDimensions);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            MaximumValueBytes);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            MaximumMetricIdBytes);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            MaximumPreprocessorIdBytes);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            MaximumConnectionsPerLayer);
    }
}
```

## 7. Construct the loaded index with the preprocessor

Find:

```csharp
var index = new HnswIndex<T>(
    dimensions,
    distanceMetric,
    options)
{
    _randomState = randomState,
    _entryPointId = entryPointId,
    _maxLevel = maxLevel
};
```

Change it to:

```csharp
var index = new HnswIndex<T>(
    dimensions,
    distanceMetric,
    options,
    vectorPreprocessor)
{
    _randomState = randomState,
    _entryPointId = entryPointId,
    _maxLevel = maxLevel
};
```

## 8. Full relevant `Load` header section

The combined code should look like this:

```csharp
public static HnswIndex<T> Load(
    Stream source,
    IDistanceMetric distanceMetric,
    IVectorPreprocessor vectorPreprocessor,
    IHnswValueCodec<T> valueCodec,
    HnswLoadLimits? limits = null,
    bool leaveOpen = false)
{
    ArgumentNullException.ThrowIfNull(source);
    ArgumentNullException.ThrowIfNull(distanceMetric);
    ArgumentNullException.ThrowIfNull(vectorPreprocessor);
    ArgumentNullException.ThrowIfNull(valueCodec);

    if (!source.CanRead)
    {
        throw new ArgumentException(
            "The source stream must be readable.",
            nameof(source));
    }

    limits ??= new HnswLoadLimits();
    limits.Validate();

    using var reader = new HnswBinaryReader(
        source,
        leaveOpen);

    byte[] magic = reader.ReadBytes(
        PersistenceMagic.Length);

    if (!magic.AsSpan().SequenceEqual(PersistenceMagic))
    {
        throw new InvalidDataException(
            "The stream is not an HNSW index.");
    }

    uint version = reader.ReadUInt32();

    if (version < MinimumSupportedPersistenceVersion ||
        version > PersistenceVersion)
    {
        throw new NotSupportedException(
            $"HNSW persistence version {version} is not supported. " +
            $"Supported versions are " +
            $"{MinimumSupportedPersistenceVersion} through " +
            $"{PersistenceVersion}.");
    }

    uint flags = reader.ReadUInt32();

    if (flags != PersistenceFlags)
    {
        throw new NotSupportedException(
            $"Unsupported HNSW persistence flags: 0x{flags:X8}.");
    }

    string persistedMetricId = reader.ReadString(
        limits.MaximumMetricIdBytes);

    if (!string.Equals(
            persistedMetricId,
            distanceMetric.PersistentId,
            StringComparison.Ordinal))
    {
        throw new InvalidDataException(
            $"The index uses distance metric " +
            $"'{persistedMetricId}', but " +
            $"'{distanceMetric.PersistentId}' was provided.");
    }

    string persistedPreprocessorId = version >= 3
        ? reader.ReadString(
            limits.MaximumPreprocessorIdBytes)
        : NoOpVectorPreprocessor.Instance.PersistentId;

    if (!string.Equals(
            persistedPreprocessorId,
            vectorPreprocessor.PersistentId,
            StringComparison.Ordinal))
    {
        throw new InvalidDataException(
            $"The index uses vector preprocessor " +
            $"'{persistedPreprocessorId}', but " +
            $"'{vectorPreprocessor.PersistentId}' was provided.");
    }

    int dimensions = reader.ReadInt32();

    // Continue reading options and nodes...
```

## 9. Updated path overload

```csharp
public static HnswIndex<T> Load(
    string path,
    IDistanceMetric distanceMetric,
    IVectorPreprocessor vectorPreprocessor,
    IHnswValueCodec<T> valueCodec,
    HnswLoadLimits? limits = null)
{
    ArgumentException.ThrowIfNullOrWhiteSpace(path);

    using var stream = new FileStream(
        path,
        FileMode.Open,
        FileAccess.Read,
        FileShare.Read,
        bufferSize: 1024 * 1024,
        options: FileOptions.SequentialScan);

    return Load(
        stream,
        distanceMetric,
        vectorPreprocessor,
        valueCodec,
        limits,
        leaveOpen: false);
}
```

## 10. Usage

For normalized cosine:

```csharp
var metric = new NormalizedCosineDistance();
var preprocessor =
    UnitLengthVectorPreprocessor.Instance;
var codec = new Utf8StringValueCodec();

using var index = new HnswIndex<string>(
    dimensions: 768,
    distanceMetric: metric,
    options: new HnswOptions(),
    vectorPreprocessor: preprocessor);

index.Save("vectors.hnsw", codec);

using HnswIndex<string> loaded =
    HnswIndex<string>.Load(
        "vectors.hnsw",
        metric,
        preprocessor,
        codec);
```

For older version 1 or 2 indexes, load with the no-op preprocessor:

```csharp
using HnswIndex<string> loaded =
    HnswIndex<string>.Load(
        "old-vectors.hnsw",
        new CosineDistance(),
        NoOpVectorPreprocessor.Instance,
        new Utf8StringValueCodec());
```

The version 3 header now begins with:

```text
Magic
Version
Flags
Distance metric ID
Vector preprocessor ID
Dimensions
...
```

Do not add the field without incrementing the version, because that would make existing files parse incorrectly.