using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;
using System;
using System.Collections.Generic;
using System.Text;
using System.Xml.Linq;

namespace GraphRag.Hnsw6
{
    public sealed partial class HnswIndex<T> : IDisposable
    {
        /// <summary>
        /// Saves the index and its nodes to a writable stream.
        /// </summary>
        /// <param name="destination">The destination stream to write the index data to.</param>
        /// <param name="valueCodec">The codec used to encode node values.</param>
        /// <param name="leaveOpen">Whether to leave the destination stream open after the index is written.</param>
        /// <exception cref="ArgumentException">The destination stream is not writable.</exception>
        /// <exception cref="InvalidOperationException">The value codec returns null when encoding a node value.</exception>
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
                writer.WriteString(_vectorPreprocessor.PersistentId);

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
                    writer.WriteBoolean(node.IsDeleted);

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

        /// <summary>
        /// Saves the index atomically to the specified file path.
        /// </summary>
        /// <remarks>The index is written to a temporary file in the destination directory and moved to
        /// <paramref name="path" /> only after the save completes successfully.</remarks>
        /// <param name="path">The destination file path.</param>
        /// <param name="valueCodec">The codec used to serialize index values.</param>
        /// <exception cref="ArgumentException">Raised when <paramref name="path" /> is null, empty, whitespace, or has no parent directory.</exception>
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

        /// <summary>
        /// Loads an HNSW index from a persisted binary stream.
        /// </summary>
        /// <param name="source">The readable stream containing the persisted index.</param>
        /// <param name="distanceMetric">The distance metric used to interpret the persisted vectors.</param>
        /// <param name="vectorPreprocessor">The vector preprocessor used to transform vectors after loading.</param>
        /// <param name="valueCodec">The codec used to decode the persisted node values.</param>
        /// <param name="limits">The limits applied to persisted values and index metadata.</param>
        /// <param name="leaveOpen">Whether to leave the source stream open after the index is loaded.</param>
        /// <returns>The loaded HNSW index.</returns>
        /// <exception cref="ArgumentException">The source stream is not readable.</exception>
        /// <exception cref="InvalidDataException">The persisted index metadata or graph is invalid, the persisted metric or preprocessor differs from the
        /// supplied implementations, or a node value cannot be decoded.</exception>
        /// <exception cref="NotSupportedException">The persistence version or flags are unsupported.</exception>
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

            byte[] magic = reader.ReadBytes(PersistenceMagic.Length);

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
                options,
                vectorPreprocessor)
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

                    bool isDeleted = version >= 2 && reader.ReadBoolean();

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
                        level,
                        isDeleted);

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

                    if (isDeleted)
                    {
                        index._deletedCount++;
                    }
                    else
                    {
                        index._activeCount++;
                    }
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

        /// <summary>
        /// Loads an HNSW index from a file.
        /// </summary>
        /// <param name="path">The path of the file containing the serialized index.</param>
        /// <param name="distanceMetric">The metric used to calculate distances between vectors.</param>
        /// <param name="vectorPreprocessor">The preprocessor used for vector normalization or transformation.</param>
        /// <param name="valueCodec">The codec used to deserialize index values.</param>
        /// <param name="limits">The limits applied while loading the index.</param>
        /// <returns>The HNSW index loaded from the file.</returns>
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

        /// <summary>
        /// Validates the loaded graph's entry point and neighbor layer references.
        /// </summary>
        /// <exception cref="InvalidDataException">The entry point is invalid, 
        /// is not on the maximum level, or a node references a neighbor 
        /// that does not reach the referenced layer.</exception>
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
    }
}
