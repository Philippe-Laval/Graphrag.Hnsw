# Persistence with an explicit, versioned binary format

The cleanest design is to persist the graph separately from application-specific values, using a pluggable codec for `T`.

The format below provides:

- A fixed magic header.
- An explicit format version.
- Explicit little-endian encoding.
- Distance-metric identification.
- Persisted HNSW configuration and PRNG state.
- Node vectors, values, hierarchy levels, and adjacency lists.
- CRC-32 corruption detection.
- Defensive limits when loading untrusted or damaged files.
- Atomic-style save-to-temp-then-replace for file paths.

## 1. Add the required namespaces

```csharp
using System.Buffers.Binary;
using System.Text;
```

## 2. Add a persistent identifier to distance metrics

Replace `IDistanceMetric` with:

```csharp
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
```

Update the implementations:

```csharp
public sealed class EuclideanDistance : IDistanceMetric
{
    public string PersistentId => "euclidean-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                "Vectors must have the same dimensionality.");
        }

        double squaredDistance = 0;

        for (int i = 0; i < left.Length; i++)
        {
            double difference = left[i] - right[i];
            squaredDistance += difference * difference;
        }

        return (float)Math.Sqrt(squaredDistance);
    }
}

public sealed class CosineDistance : IDistanceMetric
{
    public string PersistentId => "cosine-v1";

    public float Distance(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException(
                "Vectors must have the same dimensionality.");
        }

        double dotProduct = 0;
        double leftMagnitudeSquared = 0;
        double rightMagnitudeSquared = 0;

        for (int i = 0; i < left.Length; i++)
        {
            double leftValue = left[i];
            double rightValue = right[i];

            dotProduct += leftValue * rightValue;
            leftMagnitudeSquared += leftValue * leftValue;
            rightMagnitudeSquared += rightValue * rightValue;
        }

        if (leftMagnitudeSquared == 0 ||
            rightMagnitudeSquared == 0)
        {
            throw new ArgumentException(
                "Cosine distance is undefined for zero vectors.");
        }

        double similarity = dotProduct /
            Math.Sqrt(leftMagnitudeSquared * rightMagnitudeSquared);

        similarity = Math.Clamp(similarity, -1.0, 1.0);

        return (float)(1.0 - similarity);
    }
}
```

## 3. Add a codec for values

This avoids coupling the index to JSON, protobuf, MessagePack, or any particular serializer.

```csharp
public interface IHnswValueCodec<T>
{
    byte[] Encode(T value);

    T Decode(ReadOnlySpan<byte> data);
}
```

A UTF-8 string codec:

```csharp
public sealed class Utf8StringValueCodec : IHnswValueCodec<string>
{
    public byte[] Encode(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return Encoding.UTF8.GetBytes(value);
    }

    public string Decode(ReadOnlySpan<byte> data)
    {
        return Encoding.UTF8.GetString(data);
    }
}
```

For JSON-serializable values:

```csharp
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;

public sealed class JsonValueCodec<T> : IHnswValueCodec<T>
{
    private readonly JsonTypeInfo<T> _typeInfo;

    public JsonValueCodec(JsonTypeInfo<T> typeInfo)
    {
        ArgumentNullException.ThrowIfNull(typeInfo);
        _typeInfo = typeInfo;
    }

    public byte[] Encode(T value)
    {
        return JsonSerializer.SerializeToUtf8Bytes(value, _typeInfo);
    }

    public T Decode(ReadOnlySpan<byte> data)
    {
        return JsonSerializer.Deserialize(data, _typeInfo)
            ?? throw new InvalidDataException(
                "The persisted value deserialized to null.");
    }
}
```

Using source-generated `JsonTypeInfo<T>` avoids reflection-heavy serialization.

## 4. Add defensive load limits

```csharp
public sealed record HnswLoadLimits
{
    public int MaximumNodes { get; init; } = 10_000_000;

    public int MaximumDimensions { get; init; } = 65_536;

    public int MaximumValueBytes { get; init; } = 16 * 1024 * 1024;

    public int MaximumMetricIdBytes { get; init; } = 1_024;

    public int MaximumConnectionsPerLayer { get; init; } = 1_000_000;

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumNodes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumDimensions);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumValueBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            MaximumMetricIdBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(
            MaximumConnectionsPerLayer);
    }
}
```

## 5. Replace `Random` with persisted PRNG state

In `HnswIndex<T>`, remove:

```csharp
private readonly Random _random;
```

Add:

```csharp
private ulong _randomState;
```

In the constructor, replace:

```csharp
_random = new Random(_options.RandomSeed);
```

with:

```csharp
_randomState = CreateInitialRandomState(_options.RandomSeed);
```

Replace `GenerateRandomLevel()` with:

```csharp
private int GenerateRandomLevel()
{
    double sample = Math.Max(
        NextRandomDouble(),
        double.Epsilon);

    double rawLevel = -Math.Log(sample) * _levelMultiplier;
    int level = (int)rawLevel;

    return Math.Min(level, _options.MaximumLevel);
}

private double NextRandomDouble()
{
    // SplitMix64. Small, deterministic, and its complete state can be
    // persisted in a single UInt64.
    ulong value = NextRandomUInt64();

    // Use the upper 53 bits to produce a value in [0, 1).
    return (value >> 11) * (1.0 / (1UL << 53));
}

private ulong NextRandomUInt64()
{
    ulong value = unchecked(
        _randomState += 0x9E3779B97F4A7C15UL);

    value = (value ^ (value >> 30)) *
        0xBF58476D1CE4E5B9UL;

    value = (value ^ (value >> 27)) *
        0x94D049BB133111EBUL;

    return value ^ (value >> 31);
}

private static ulong CreateInitialRandomState(int seed)
{
    ulong state = unchecked(
        (ulong)(long)seed ^ 0xD1B54A32D192ED03UL);

    // Avoid retaining an obvious all-zero state.
    return state == 0
        ? 0xA0761D6478BD642FUL
        : state;
}
```

Persisting this state means future insertions after loading continue from the same deterministic random sequence.

## 6. Add persistence methods to `HnswIndex<T>`

Add these constants near the top of the class:

```csharp
private static ReadOnlySpan<byte> PersistenceMagic =>
[
    (byte)'H',
    (byte)'N',
    (byte)'S',
    (byte)'W',
    (byte)'I',
    (byte)'D',
    (byte)'X',
    0
];

private const uint PersistenceVersion = 1;
private const uint PersistenceFlags = 0;
```

Then add the following methods inside `HnswIndex<T>`:

```csharp
public void Save(
    Stream destination,
    IHnswValueCodec<T> valueCodec,
    bool leaveOpen = false)
{
    ThrowIfDisposed();
    ArgumentNullException.ThrowIfNull(destination);
    ArgumentNullException.ThrowIfNull(valueCodec);

    if (!destination.CanWrite)
    {
        throw new ArgumentException(
            "The destination stream must be writable.",
            nameof(destination));
    }

    _lock.EnterReadLock();

    try
    {
        using var writer = new HnswBinaryWriter(
            destination,
            leaveOpen);

        writer.WriteBytes(PersistenceMagic);
        writer.WriteUInt32(PersistenceVersion);
        writer.WriteUInt32(PersistenceFlags);

        writer.WriteString(_distanceMetric.PersistentId);

        writer.WriteInt32(_dimensions);
        writer.WriteInt32(_options.M);
        writer.WriteInt32(_options.EfConstruction);
        writer.WriteInt32(_options.DefaultEfSearch);
        writer.WriteInt32(_options.MaximumLevel);
        writer.WriteInt32(_options.RandomSeed);

        writer.WriteUInt64(_randomState);

        writer.WriteInt32(_entryPointId);
        writer.WriteInt32(_maxLevel);
        writer.WriteInt32(_nodes.Count);

        for (int nodeIndex = 0;
             nodeIndex < _nodes.Count;
             nodeIndex++)
        {
            Node node = _nodes[nodeIndex];

            writer.WriteInt32(node.Id);
            writer.WriteInt32(node.Level);

            byte[] encodedValue = valueCodec.Encode(node.Value)
                ?? throw new InvalidOperationException(
                    "The value codec returned null.");

            writer.WriteInt32(encodedValue.Length);
            writer.WriteBytes(encodedValue);

            writer.WriteInt32(node.Vector.Length);

            for (int dimension = 0;
                 dimension < node.Vector.Length;
                 dimension++)
            {
                writer.WriteSingle(node.Vector[dimension]);
            }

            writer.WriteInt32(node.Neighbors.Length);

            for (int layer = 0;
                 layer < node.Neighbors.Length;
                 layer++)
            {
                List<int> neighbors = node.Neighbors[layer];

                writer.WriteInt32(neighbors.Count);

                for (int neighborIndex = 0;
                     neighborIndex < neighbors.Count;
                     neighborIndex++)
                {
                    writer.WriteInt32(neighbors[neighborIndex]);
                }
            }
        }

        writer.WriteChecksum();
        writer.Flush();
    }
    finally
    {
        _lock.ExitReadLock();
    }
}

public void Save(
    string path,
    IHnswValueCodec<T> valueCodec)
{
    ThrowIfDisposed();
    ArgumentException.ThrowIfNullOrWhiteSpace(path);
    ArgumentNullException.ThrowIfNull(valueCodec);

    string fullPath = Path.GetFullPath(path);
    string? directory = Path.GetDirectoryName(fullPath);

    if (string.IsNullOrEmpty(directory))
    {
        throw new ArgumentException(
            "The path must have a parent directory.",
            nameof(path));
    }

    Directory.CreateDirectory(directory);

    string temporaryPath = Path.Combine(
        directory,
        $".{Path.GetFileName(fullPath)}.{Guid.NewGuid():N}.tmp");

    try
    {
        using (var stream = new FileStream(
                   temporaryPath,
                   FileMode.CreateNew,
                   FileAccess.Write,
                   FileShare.None,
                   bufferSize: 1024 * 1024,
                   options: FileOptions.SequentialScan))
        {
            Save(
                stream,
                valueCodec,
                leaveOpen: true);

            stream.Flush(flushToDisk: true);
        }

        File.Move(
            temporaryPath,
            fullPath,
            overwrite: true);
    }
    finally
    {
        try
        {
            if (File.Exists(temporaryPath))
            {
                File.Delete(temporaryPath);
            }
        }
        catch
        {
            // Preserve the original save exception. A failed cleanup leaves
            // only a uniquely named temporary file.
        }
    }
}

public static HnswIndex<T> Load(
    Stream source,
    IDistanceMetric distanceMetric,
    IHnswValueCodec<T> valueCodec,
    HnswLoadLimits? limits = null,
    bool leaveOpen = false)
{
    ArgumentNullException.ThrowIfNull(source);
    ArgumentNullException.ThrowIfNull(distanceMetric);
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

    byte[] magic = reader.ReadBytes(PersistenceMagic.Length);

    if (!magic.AsSpan().SequenceEqual(PersistenceMagic))
    {
        throw new InvalidDataException(
            "The stream is not an HNSW index.");
    }

    uint version = reader.ReadUInt32();

    if (version != PersistenceVersion)
    {
        throw new NotSupportedException(
            $"HNSW persistence version {version} is not supported. " +
            $"This implementation supports version " +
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

    int dimensions = reader.ReadInt32();

    if (dimensions <= 0 ||
        dimensions > limits.MaximumDimensions)
    {
        throw new InvalidDataException(
            $"Invalid vector dimension count: {dimensions}.");
    }

    var options = new HnswOptions
    {
        M = reader.ReadInt32(),
        EfConstruction = reader.ReadInt32(),
        DefaultEfSearch = reader.ReadInt32(),
        MaximumLevel = reader.ReadInt32(),
        RandomSeed = reader.ReadInt32()
    };

    try
    {
        options.Validate();
    }
    catch (ArgumentOutOfRangeException exception)
    {
        throw new InvalidDataException(
            "The persisted HNSW configuration is invalid.",
            exception);
    }
    catch (OverflowException exception)
    {
        throw new InvalidDataException(
            "The persisted HNSW configuration overflowed.",
            exception);
    }

    ulong randomState = reader.ReadUInt64();
    int entryPointId = reader.ReadInt32();
    int maxLevel = reader.ReadInt32();
    int nodeCount = reader.ReadInt32();

    if (nodeCount < 0 ||
        nodeCount > limits.MaximumNodes)
    {
        throw new InvalidDataException(
            $"Invalid node count: {nodeCount}.");
    }

    if (nodeCount == 0)
    {
        if (entryPointId != -1 || maxLevel != -1)
        {
            throw new InvalidDataException(
                "An empty index must not have an entry point.");
        }
    }
    else
    {
        if ((uint)entryPointId >= (uint)nodeCount)
        {
            throw new InvalidDataException(
                $"Invalid entry-point identifier: {entryPointId}.");
        }

        if (maxLevel < 0 ||
            maxLevel > options.MaximumLevel)
        {
            throw new InvalidDataException(
                $"Invalid maximum level: {maxLevel}.");
        }
    }

    var index = new HnswIndex<T>(
        dimensions,
        distanceMetric,
        options)
    {
        _randomState = randomState,
        _entryPointId = entryPointId,
        _maxLevel = maxLevel
    };

    try
    {
        for (int expectedNodeId = 0;
             expectedNodeId < nodeCount;
             expectedNodeId++)
        {
            int nodeId = reader.ReadInt32();

            if (nodeId != expectedNodeId)
            {
                throw new InvalidDataException(
                    $"Expected node identifier {expectedNodeId}, " +
                    $"but found {nodeId}.");
            }

            int level = reader.ReadInt32();

            if (level < 0 ||
                level > options.MaximumLevel)
            {
                throw new InvalidDataException(
                    $"Node {nodeId} has invalid level {level}.");
            }

            int valueLength = reader.ReadInt32();

            if (valueLength < 0 ||
                valueLength > limits.MaximumValueBytes)
            {
                throw new InvalidDataException(
                    $"Node {nodeId} has invalid encoded value length " +
                    $"{valueLength}.");
            }

            byte[] encodedValue = reader.ReadBytes(valueLength);

            T value;

            try
            {
                value = valueCodec.Decode(encodedValue);
            }
            catch (Exception exception)
                when (exception is not OutOfMemoryException)
            {
                throw new InvalidDataException(
                    $"Could not decode the value for node {nodeId}.",
                    exception);
            }

            int vectorLength = reader.ReadInt32();

            if (vectorLength != dimensions)
            {
                throw new InvalidDataException(
                    $"Node {nodeId} has {vectorLength} dimensions; " +
                    $"{dimensions} were expected.");
            }

            var vector = new float[dimensions];

            for (int dimension = 0;
                 dimension < dimensions;
                 dimension++)
            {
                float component = reader.ReadSingle();

                if (!float.IsFinite(component))
                {
                    throw new InvalidDataException(
                        $"Node {nodeId}, vector component " +
                        $"{dimension}, is not finite.");
                }

                vector[dimension] = component;
            }

            int layerCount = reader.ReadInt32();

            if (layerCount != level + 1)
            {
                throw new InvalidDataException(
                    $"Node {nodeId} declares {layerCount} layers, " +
                    $"but its level is {level}.");
            }

            var node = new Node(
                nodeId,
                value,
                vector,
                level);

            for (int layer = 0;
                 layer < layerCount;
                 layer++)
            {
                int neighborCount = reader.ReadInt32();

                int expectedMaximum = layer == 0
                    ? checked(options.M * 2)
                    : options.M;

                int allowedMaximum = Math.Min(
                    limits.MaximumConnectionsPerLayer,
                    expectedMaximum);

                if (neighborCount < 0 ||
                    neighborCount > allowedMaximum)
                {
                    throw new InvalidDataException(
                        $"Node {nodeId}, layer {layer}, has invalid " +
                        $"neighbor count {neighborCount}.");
                }

                List<int> neighbors = node.Neighbors[layer];
                var uniqueNeighbors = new HashSet<int>();

                for (int neighborIndex = 0;
                     neighborIndex < neighborCount;
                     neighborIndex++)
                {
                    int neighborId = reader.ReadInt32();

                    if ((uint)neighborId >= (uint)nodeCount)
                    {
                        throw new InvalidDataException(
                            $"Node {nodeId}, layer {layer}, references " +
                            $"invalid neighbor {neighborId}.");
                    }

                    if (neighborId == nodeId)
                    {
                        throw new InvalidDataException(
                            $"Node {nodeId}, layer {layer}, references " +
                            "itself.");
                    }

                    if (!uniqueNeighbors.Add(neighborId))
                    {
                        throw new InvalidDataException(
                            $"Node {nodeId}, layer {layer}, contains " +
                            $"duplicate neighbor {neighborId}.");
                    }

                    neighbors.Add(neighborId);
                }
            }

            index._nodes.Add(node);
        }

        reader.ValidateChecksum();
        index.ValidateLoadedGraph();

        return index;
    }
    catch
    {
        index.Dispose();
        throw;
    }
}

public static HnswIndex<T> Load(
    string path,
    IDistanceMetric distanceMetric,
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
        valueCodec,
        limits,
        leaveOpen: false);
}

private void ValidateLoadedGraph()
{
    if (_nodes.Count == 0)
    {
        return;
    }

    if (_entryPointId < 0 ||
        _entryPointId >= _nodes.Count)
    {
        throw new InvalidDataException(
            "The loaded entry point does not exist.");
    }

    if (_nodes[_entryPointId].Level != _maxLevel)
    {
        throw new InvalidDataException(
            "The loaded entry point is not on the maximum level.");
    }

    for (int nodeId = 0;
         nodeId < _nodes.Count;
         nodeId++)
    {
        Node node = _nodes[nodeId];

        for (int layer = 0;
             layer <= node.Level;
             layer++)
        {
            List<int> neighbors = node.Neighbors[layer];

            for (int i = 0;
                 i < neighbors.Count;
                 i++)
            {
                Node neighbor = _nodes[neighbors[i]];

                if (neighbor.Level < layer)
                {
                    throw new InvalidDataException(
                        $"Node {nodeId} references node {neighbor.Id} " +
                        $"on layer {layer}, but that neighbor only " +
                        $"reaches level {neighbor.Level}.");
                }
            }
        }
    }
}
```

## 7. Add the binary reader and writer

These classes make the byte order explicit and calculate CRC-32 over the complete payload.

```csharp
internal sealed class HnswBinaryWriter : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private uint _crc = Crc32.InitialValue;
    private bool _checksumWritten;
    private bool _disposed;

    public HnswBinaryWriter(
        Stream stream,
        bool leaveOpen)
    {
        _stream = stream;
        _leaveOpen = leaveOpen;
    }

    public void WriteInt32(int value)
    {
        Span<byte> buffer = stackalloc byte[sizeof(int)];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, value);
        WriteBytes(buffer);
    }

    public void WriteUInt32(uint value)
    {
        Span<byte> buffer = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(buffer, value);
        WriteBytes(buffer);
    }

    public void WriteUInt64(ulong value)
    {
        Span<byte> buffer = stackalloc byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(buffer, value);
        WriteBytes(buffer);
    }

    public void WriteSingle(float value)
    {
        WriteInt32(BitConverter.SingleToInt32Bits(value));
    }

    public void WriteString(string value)
    {
        ArgumentNullException.ThrowIfNull(value);

        int byteCount = Encoding.UTF8.GetByteCount(value);
        WriteInt32(byteCount);

        if (byteCount == 0)
        {
            return;
        }

        byte[] buffer = Encoding.UTF8.GetBytes(value);
        WriteBytes(buffer);
    }

    public void WriteBytes(ReadOnlySpan<byte> data)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_checksumWritten)
        {
            throw new InvalidOperationException(
                "No data may be written after the checksum.");
        }

        _stream.Write(data);
        _crc = Crc32.Update(_crc, data);
    }

    public void WriteChecksum()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_checksumWritten)
        {
            throw new InvalidOperationException(
                "The checksum has already been written.");
        }

        uint checksum = Crc32.Finalize(_crc);

        Span<byte> buffer = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(
            buffer,
            checksum);

        // The checksum does not include itself.
        _stream.Write(buffer);
        _checksumWritten = true;
    }

    public void Flush()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _stream.Flush();
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        if (!_leaveOpen)
        {
            _stream.Dispose();
        }

        _disposed = true;
    }
}

internal sealed class HnswBinaryReader : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private uint _crc = Crc32.InitialValue;
    private bool _checksumValidated;
    private bool _disposed;

    public HnswBinaryReader(
        Stream stream,
        bool leaveOpen)
    {
        _stream = stream;
        _leaveOpen = leaveOpen;
    }

    public int ReadInt32()
    {
        Span<byte> buffer = stackalloc byte[sizeof(int)];
        ReadExactlyAndHash(buffer);

        return BinaryPrimitives.ReadInt32LittleEndian(buffer);
    }

    public uint ReadUInt32()
    {
        Span<byte> buffer = stackalloc byte[sizeof(uint)];
        ReadExactlyAndHash(buffer);

        return BinaryPrimitives.ReadUInt32LittleEndian(buffer);
    }

    public ulong ReadUInt64()
    {
        Span<byte> buffer = stackalloc byte[sizeof(ulong)];
        ReadExactlyAndHash(buffer);

        return BinaryPrimitives.ReadUInt64LittleEndian(buffer);
    }

    public float ReadSingle()
    {
        return BitConverter.Int32BitsToSingle(ReadInt32());
    }

    public string ReadString(int maximumByteLength)
    {
        int length = ReadInt32();

        if (length < 0 ||
            length > maximumByteLength)
        {
            throw new InvalidDataException(
                $"Invalid UTF-8 string length: {length}.");
        }

        if (length == 0)
        {
            return string.Empty;
        }

        byte[] bytes = ReadBytes(length);

        try
        {
            return new UTF8Encoding(
                encoderShouldEmitUTF8Identifier: false,
                throwOnInvalidBytes: true)
                .GetString(bytes);
        }
        catch (DecoderFallbackException exception)
        {
            throw new InvalidDataException(
                "The persisted string is not valid UTF-8.",
                exception);
        }
    }

    public byte[] ReadBytes(int count)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (count < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }

        var data = new byte[count];
        ReadExactlyAndHash(data);
        return data;
    }

    public void ValidateChecksum()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_checksumValidated)
        {
            throw new InvalidOperationException(
                "The checksum has already been validated.");
        }

        Span<byte> checksumBuffer = stackalloc byte[sizeof(uint)];

        try
        {
            _stream.ReadExactly(checksumBuffer);
        }
        catch (EndOfStreamException exception)
        {
            throw new InvalidDataException(
                "The persisted index does not contain a checksum.",
                exception);
        }

        uint expected = BinaryPrimitives.ReadUInt32LittleEndian(
            checksumBuffer);

        uint actual = Crc32.Finalize(_crc);

        if (expected != actual)
        {
            throw new InvalidDataException(
                $"The HNSW index checksum is invalid. " +
                $"Expected 0x{expected:X8}, calculated 0x{actual:X8}.");
        }

        // Reject appended bytes. This catches accidental concatenation and
        // ensures the complete stream conforms to this format.
        if (_stream.ReadByte() != -1)
        {
            throw new InvalidDataException(
                "Unexpected data was found after the HNSW checksum.");
        }

        _checksumValidated = true;
    }

    private void ReadExactlyAndHash(Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_checksumValidated)
        {
            throw new InvalidOperationException(
                "No data may be read after checksum validation.");
        }

        try
        {
            _stream.ReadExactly(destination);
        }
        catch (EndOfStreamException exception)
        {
            throw new InvalidDataException(
                "The persisted HNSW index ended unexpectedly.",
                exception);
        }

        _crc = Crc32.Update(_crc, destination);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        if (!_leaveOpen)
        {
            _stream.Dispose();
        }

        _disposed = true;
    }
}
```

## 8. Add CRC-32

```csharp
internal static class Crc32
{
    public const uint InitialValue = 0xFFFF_FFFF;

    private const uint Polynomial = 0xEDB8_8320;

    private static readonly uint[] Table = CreateTable();

    public static uint Update(
        uint current,
        ReadOnlySpan<byte> data)
    {
        uint crc = current;

        for (int i = 0; i < data.Length; i++)
        {
            int tableIndex = (byte)(crc ^ data[i]);
            crc = Table[tableIndex] ^ (crc >> 8);
        }

        return crc;
    }

    public static uint Finalize(uint current)
    {
        return current ^ 0xFFFF_FFFF;
    }

    private static uint[] CreateTable()
    {
        var table = new uint[256];

        for (uint index = 0;
             index < table.Length;
             index++)
        {
            uint value = index;

            for (int bit = 0; bit < 8; bit++)
            {
                value = (value & 1) != 0
                    ? Polynomial ^ (value >> 1)
                    : value >> 1;
            }

            table[index] = value;
        }

        return table;
    }
}
```

## Usage

```csharp
using VectorSearch;

var codec = new Utf8StringValueCodec();

var options = new HnswOptions
{
    M = 16,
    EfConstruction = 200,
    DefaultEfSearch = 80,
    RandomSeed = 12345
};

using (var index = new HnswIndex<string>(
           dimensions: 3,
           distanceMetric: new CosineDistance(),
           options))
{
    index.Add("red", [1.0f, 0.0f, 0.0f]);
    index.Add("green", [0.0f, 1.0f, 0.0f]);
    index.Add("orange", [0.9f, 0.2f, 0.0f]);

    index.Save("vectors.hnsw", codec);
}

using var loadedIndex = HnswIndex<string>.Load(
    "vectors.hnsw",
    distanceMetric: new CosineDistance(),
    valueCodec: codec);

var results = loadedIndex.Search(
    query: [1.0f, 0.1f, 0.0f],
    k: 2);

foreach (var result in results)
{
    Console.WriteLine(
        $"{result.Value}: {result.Distance:F4}");
}
```

## Version 1 binary layout

```text
8 bytes   Magic: "HNSWIDX\0"
UInt32    Format version
UInt32    Feature flags
String    Distance metric persistent ID

Int32     Dimensions
Int32     M
Int32     EfConstruction
Int32     DefaultEfSearch
Int32     MaximumLevel
Int32     RandomSeed
UInt64    PRNG state

Int32     Entry-point node ID
Int32     Maximum graph level
Int32     Node count

Repeated node records:
    Int32     Node ID
    Int32     Node level

    Int32     Encoded value byte length
    Byte[]    Encoded value

    Int32     Vector dimension count
    Single[]  Vector components

    Int32     Layer count
    Repeated layer records:
        Int32   Neighbor count
        Int32[] Neighbor node IDs

UInt32    CRC-32 of every preceding byte
```

When the layout changes incompatibly, increment `PersistenceVersion`. Do not silently reinterpret old fields; add a version-specific reader or migration path.