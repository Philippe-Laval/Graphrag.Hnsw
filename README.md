## Introduction

This is a self-contained, in-memory HNSW implementation targeting .NET 10+ / C# 14. 
It follows the core HNSW design: randomly assigned hierarchical levels, 
greedy traversal on upper layers, efConstruction candidate exploration during insertion, 
and configurable efSearch during queries. 
The original HNSW paper describes this layered proximity-graph approach 
and its neighbor-selection heuristic. (https://arxiv.org/abs/1603.09320)


## Important production considerations

This implementation GraphRag.Hnsw is suitable as a clear foundation, but a large production index would usually add (see below
GraphRag.Hnsw2 to GraphRag.Hnsw6) :

- **SIMD-accelerated distance calculations**, using `System.Numerics.Vector<T>` or hardware intrinsics.
- **Normalized vectors at ingestion** for faster cosine distance.
- Persistence with an explicit, versioned binary format.
- Deletion support using tombstones, followed by periodic rebuilding.
- Allocation reduction through pooled visited sets and reusable priority queues.
- Sharding for indexes too large for a single process.
- Recall benchmarks against exact brute-force search before selecting `M`, `efConstruction`, and `efSearch`.
- Crash-safe insertion or copy-on-write graph snapshots.

HNSW is approximate: increasing `efSearch` generally improves recall while increasing query cost, and increasing `efConstruction` generally improves graph quality while increasing index-build cost. The layered graph and diversified-neighbor selection are central features of the published algorithm. [https://arxiv.org/abs/1603.09320](https://arxiv.org/abs/1603.09320)

## Implementation roadmap

We have implemented the different versions of HNSW in separate projects, each adding new features:

- GraphRag.Hnsw : Initial implementation of HNSW with basic insertion and search.
- GraphRag.Hnsw2 : Persistence with an explicit, versioned binary format.
- GraphRag.Hnsw3 : 
	- Deletion support using tombstones, followed by periodic rebuilding.
	- Normalized vectors at ingestion for faster cosine distance.
- GraphRag.Hnsw4 : SIMD-accelerated distance calculations, using `System.Numerics.Vector<T>`
- GraphRag.Hnsw5 : Allocation reduction through pooled visited sets and reusable priority queues
- GraphRag.Hnsw6 :
	- Sharding for indexes too large for a single process.
	- Recall benchmarks against exact brute-force search before selecting `M`, `efConstruction`, and `efSearch`.
	- Crash-safe insertion or copy-on-write graph snapshots.
