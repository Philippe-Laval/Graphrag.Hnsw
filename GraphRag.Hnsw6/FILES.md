# GraphRag.Hnsw6 – File description

Most complete version: the `GraphRag.Hnsw5` base plus a **crash-safe store**, a **bulk builder**, **sharding** and **recall benchmarks**.

## Root files

| File | Description |
|---|---|
| `HnswIndex.cs` | Thread-safe HNSW index (add, search). |
| `HnswIndexDelete.cs` | Node deletion. |
| `HnswIndexSave.cs` | Save/load. |
| `HnswIndexPool.cs` | Index pool. |
| `HnswBulkBuilder.cs` | Bulk index construction. |
| `CrashSafeHnswStore.cs` | Persistent store that is safe against crashes. |
| `RecoveryAtStartup.cs` | Recovery at startup. |
| `HnswOptions.cs` | Index parameters. |
| `HnswSearchResult.cs` | Search result. |
| `HnswRebuildResult.cs` | Result of a rebuild. |
| `HnswLoadLimits.cs` | Safety limits applied on load. |
| `HnswBinaryWriter.cs` / `HnswBinaryReader.cs` | Binary format writer / reader. |
| `Crc32.cs` | CRC32 checksum. |
| `VectorNormalization.cs` | Normalization helpers. |
| `Delete.md`, `FILE_FORMAT.md`, `README.md` | Documentation (deletion, file format, general). |

## Benchmarks/

| File | Description |
|---|---|
| `BenchmarkDocument.cs` | Test document. |
| `BenchmarkQuery.cs` | Test query. |
| `BenchmarkGroundTruth.cs` | Ground truth of expected results. |
| `ExactVectorIndex.cs` | Exact (brute-force) reference index. |
| `ExactSearchResult.cs` | Exact search result. |
| `HnswBenchmarkConfiguration.cs` | Benchmark configuration. |
| `HnswConfigurationGrid.cs` | Grid of configurations to test. |
| `HnswRecallBenchmark.cs` | Recall benchmark runner. |
| `HnswBenchmarkResult.cs` | Benchmark result. |
| `HnswBenchmarkSelection.cs` | Selection of the best configuration. |
| `HnswBenchmarkCsv.cs` | CSV export. |
| `RecallCalculator.cs` | Recall computation. |

## Sharding/

| File | Description |
|---|---|
| `ShardedHnswIndex.cs` | Index spread across several shards. |
| `InProcessHnswShard.cs` | Shard hosted in the current process. |
| `StableHashShardRouter.cs` | Stable hash-based routing. |
| `ShardedNodeId.cs` | Node identifier that includes the shard. |
| `ShardedSearchResult.cs` / `ShardedSearchResponse.cs` | Result / response of a sharded search. |
| `ShardFailureMode.cs` | Policy applied when a shard fails. |
| `HnswShardException.cs` | Shard-related exception. |

## Other subfolders

| File | Description |
|---|---|
| `Codecs/JsonValueCodec.cs`, `Utf8StringValueCodec.cs` | Value codecs. |
| `Distances/CosineDistance.cs`, `EuclideanDistance.cs` | Base distances. |
| `Distances/CosineDistanceWithVector.cs`, `EuclideanDistanceWithVector.cs` | Vectorized variants. |
| `Distances/NormalizedCosineDistanceWithVector.cs` | Cosine distance for normalized vectors. |
| `Distances/SquaredEuclideanDistanceWithVector.cs` | Squared Euclidean distance. |
| `Distances/VectorDistanceHelpers.cs` | Shared helpers. |
| `Interfaces/IDistanceMetric.cs`, `IHnswValueCodec.cs`, `IVectorPreprocessor.cs` | Metric / codec / preprocessor contracts. |
| `Interfaces/IHnswShard.cs`, `IShardRouter.cs` | Shard and router contracts. |
| `VectorPreprocessors/NoOpVectorPreprocessor.cs`, `UnitLengthVectorPreprocessor.cs` | Vector preprocessors. |
