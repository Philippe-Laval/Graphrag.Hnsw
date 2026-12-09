# GraphRag.Hnsw3 – File description

Evolution of `GraphRag.Hnsw2`: adds **deletion**, **rebuild**, **vector preprocessors** and optimized metrics.

## Root files

| File | Description |
|---|---|
| `HnswIndex.cs` | Thread-safe HNSW index (add, search). |
| `HnswIndexDelete.cs` | Node deletion. |
| `HnswIndexSave.cs` | Save/load. |
| `HnswOptions.cs` | Index parameters. |
| `HnswSearchResult.cs` | Search result. |
| `HnswRebuildResult.cs` | Result of an index rebuild (compaction). |
| `HnswLoadLimits.cs` | Safety limits applied on load. |
| `HnswBinaryWriter.cs` / `HnswBinaryReader.cs` | Binary format writer / reader. |
| `Crc32.cs` | CRC32 checksum. |
| `VectorNormalization.cs` | Vector normalization helpers. |
| `Delete.md` | Deletion documentation. |
| `FILE_FORMAT.md` | File format specification. |
| `README.md` | General documentation. |

## Subfolders

| File | Description |
|---|---|
| `Codecs/JsonValueCodec.cs` | JSON value codec. |
| `Codecs/Utf8StringValueCodec.cs` | UTF-8 codec for `string`. |
| `Distances/CosineDistance.cs` | Cosine distance. |
| `Distances/EuclideanDistance.cs` | Euclidean distance. |
| `Distances/CosineDistanceWithVector.cs` | Cosine distance (vectorized variant). |
| `Distances/EuclideanDistanceWithVector.cs` | Euclidean distance (vectorized variant). |
| `Distances/NormalizedCosineDistanceWithVector.cs` | Cosine distance for already normalized vectors. |
| `Distances/SquaredEuclideanDistanceWithVector.cs` | Squared Euclidean distance. |
| `Distances/VectorDistanceHelpers.cs` | Helpers shared by the distance metrics. |
| `Interfaces/IDistanceMetric.cs` | Distance metric contract. |
| `Interfaces/IHnswValueCodec.cs` | Value serialization contract. |
| `Interfaces/IVectorPreprocessor.cs` | Vector preprocessing contract. |
| `VectorPreprocessors/NoOpVectorPreprocessor.cs` | Preprocessor that does nothing. |
| `VectorPreprocessors/UnitLengthVectorPreprocessor.cs` | Normalizes vectors to unit length. |
