# GraphRag.Hnsw5 – File description

Same base as `GraphRag.Hnsw4`, plus an **index pool** (`HnswIndexPool.cs`).

## Root files

| File | Description |
|---|---|
| `HnswIndex.cs` | Thread-safe HNSW index (add, search). |
| `HnswIndexDelete.cs` | Node deletion. |
| `HnswIndexSave.cs` | Save/load. |
| `HnswIndexPool.cs` | Pool/management of several indexes. |
| `HnswOptions.cs` | Index parameters. |
| `HnswSearchResult.cs` | Search result. |
| `HnswRebuildResult.cs` | Result of a rebuild. |
| `HnswLoadLimits.cs` | Safety limits applied on load. |
| `HnswBinaryWriter.cs` / `HnswBinaryReader.cs` | Binary format writer / reader. |
| `Crc32.cs` | CRC32 checksum. |
| `VectorNormalization.cs` | Normalization helpers. |
| `Delete.md` | Deletion documentation. |
| `FILE_FORMAT.md` | File format specification. |
| `README.md` | General documentation. |

## Subfolders

| File | Description |
|---|---|
| `Codecs/JsonValueCodec.cs`, `Utf8StringValueCodec.cs` | Value codecs (JSON, UTF-8). |
| `Distances/CosineDistance.cs`, `EuclideanDistance.cs` | Base distances. |
| `Distances/CosineDistanceWithVector.cs`, `EuclideanDistanceWithVector.cs` | Vectorized variants. |
| `Distances/NormalizedCosineDistanceWithVector.cs` | Cosine distance for normalized vectors. |
| `Distances/SquaredEuclideanDistanceWithVector.cs` | Squared Euclidean distance. |
| `Distances/VectorDistanceHelpers.cs` | Shared helpers. |
| `Interfaces/IDistanceMetric.cs`, `IHnswValueCodec.cs`, `IVectorPreprocessor.cs` | Contracts (metric, codec, preprocessor). |
| `VectorPreprocessors/NoOpVectorPreprocessor.cs` | Preprocessor that does nothing. |
| `VectorPreprocessors/UnitLengthVectorPreprocessor.cs` | Unit-length normalization. |
