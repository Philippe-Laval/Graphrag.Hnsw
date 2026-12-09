# GraphRag.Hnsw4 – File description

Same file layout as `GraphRag.Hnsw3` (HNSW index with persistence, deletion/rebuild, vector preprocessors, optimized metrics), with a revised implementation.

## Root files

| File | Description |
|---|---|
| `HnswIndex.cs` | Thread-safe HNSW index (add, search). |
| `HnswIndexDelete.cs` | Node deletion. |
| `HnswIndexSave.cs` | Save/load. |
| `HnswOptions.cs` | Index parameters. |
| `HnswSearchResult.cs` | Search result. |
| `HnswRebuildResult.cs` | Result of an index rebuild. |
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
| `Codecs/JsonValueCodec.cs` | JSON value codec. |
| `Codecs/Utf8StringValueCodec.cs` | UTF-8 codec for `string`. |
| `Distances/CosineDistance.cs`, `EuclideanDistance.cs` | Base distances. |
| `Distances/CosineDistanceWithVector.cs`, `EuclideanDistanceWithVector.cs` | Vectorized variants. |
| `Distances/NormalizedCosineDistanceWithVector.cs` | Cosine distance for normalized vectors. |
| `Distances/SquaredEuclideanDistanceWithVector.cs` | Squared Euclidean distance. |
| `Distances/VectorDistanceHelpers.cs` | Shared helpers. |
| `Interfaces/IDistanceMetric.cs` | Metric contract. |
| `Interfaces/IHnswValueCodec.cs` | Value codec contract. |
| `Interfaces/IVectorPreprocessor.cs` | Preprocessor contract. |
| `VectorPreprocessors/NoOpVectorPreprocessor.cs` | Preprocessor that does nothing. |
| `VectorPreprocessors/UnitLengthVectorPreprocessor.cs` | Unit-length normalization. |
