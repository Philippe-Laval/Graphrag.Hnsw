# GraphRag.Hnsw – File description

In-memory, thread-safe HNSW (Hierarchical Navigable Small World) index library for .NET, used for nearest-neighbor search.

## Structure

```
GraphRag.Hnsw/
├── GraphRag.Hnsw.csproj
├── README.md
├── HnswIndex.cs
├── HnswOptions.cs
├── HnswSearchResult.cs
├── Distances/
│   ├── CosineDistance.cs
│   └── EuclideanDistance.cs
└── Interfaces/
	└── IDistanceMetric.cs
```

## Files

| File | Description |
|---|---|
| `GraphRag.Hnsw.csproj` | Project file (.NET 11). |
| `README.md` | General project documentation. |
| `HnswIndex.cs` | `HnswIndex<T>` class: in-memory HNSW index. Concurrent searches, serialized mutations through `ReaderWriterLockSlim`. Vectors are copied on insertion. Exposes `Dimensions`, `Count`, `Add(value, vector)` and nearest-neighbor search. Implements `IDisposable`. |
| `HnswOptions.cs` | `HnswOptions` record: index parameters (`M`=16, `EfConstruction`=200, `DefaultEfSearch`=64, `MaximumLevel`=32, `RandomSeed`=42) and the internal `Validate()` method. |
| `HnswSearchResult.cs` | `HnswSearchResult<T>(NodeId, Value, Distance)` record struct: a search result. |
| `Interfaces/IDistanceMetric.cs` | `IDistanceMetric` interface: `Distance(left, right)` must return a finite, nonnegative value; smaller means more similar. |
| `Distances/CosineDistance.cs` | `IDistanceMetric` implementation: cosine distance. |
| `Distances/EuclideanDistance.cs` | `IDistanceMetric` implementation: Euclidean distance. |
