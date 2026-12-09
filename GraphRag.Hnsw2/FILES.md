# GraphRag.Hnsw2 – File description

Evolution of `GraphRag.Hnsw`: in-memory HNSW index with **binary persistence** (save/load) and value codecs.

## Files

| File | Description |
|---|---|
| `HnswIndex.cs` | `HnswIndex<T>` class: thread-safe HNSW index (add, search). |
| `HnswIndexSave.cs` | Part of `HnswIndex<T>` dedicated to saving and loading. |
| `HnswOptions.cs` | Index parameters (M, EfConstruction, DefaultEfSearch, etc.). |
| `HnswSearchResult.cs` | Search result (NodeId, Value, Distance). |
| `HnswLoadLimits.cs` | Safety limits applied when loading a file. |
| `HnswBinaryWriter.cs` | Writes the binary format. |
| `HnswBinaryReader.cs` | Reads the binary format. |
| `Crc32.cs` | CRC32 checksum for data integrity. |
| `Codecs/JsonValueCodec.cs` | `IHnswValueCodec<T>` codec serializing values as JSON. |
| `Codecs/Utf8StringValueCodec.cs` | Codec for `string` values in UTF-8. |
| `Distances/CosineDistance.cs` | Cosine distance. |
| `Distances/EuclideanDistance.cs` | Euclidean distance. |
| `Interfaces/IDistanceMetric.cs` | Distance metric contract. |
| `Interfaces/IHnswValueCodec.cs` | Serialization contract for values associated with vectors. |
| `FILE_FORMAT.md` | File format specification. |
| `README.md` | General documentation. |
