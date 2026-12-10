using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.Sharding;
using GraphRag.Hnsw6.VectorPreprocessors;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace GraphRag.Hnsw6.Tests.Sharding;

[TestClass]
public sealed class ShardedHnswIndexTest
{
    private float[] GetEmbedding()
    {
        return new float[] { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
    }

    private float[] GetQueryEmbedding()
    {
        return new float[] { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
    }

    [TestMethod]
    public async Task TestAddingDocuments()
    {
        // Creating local shards
        const int dimensions = 5; // 768;
        const int shardCount = 4;

        IHnswValueCodec<MyDocument> myDocumentCodec =
            new JsonValueCodec<MyDocument>(
                ApplicationJsonContext.Default.MyDocument);

        var shards = new List<IHnswShard<MyDocument>>();

        for (int i = 0; i < shardCount; i++)
        {
            var index = new HnswIndex<MyDocument>(
                dimensions,
                new NormalizedCosineDistanceWithVector(),
                new HnswOptions
                {
                    M = 16,
                    EfConstruction = 200,
                    DefaultEfSearch = 100,
                    RandomSeed = 10_000 + i
                },
                UnitLengthVectorPreprocessor.Instance);

            shards.Add(
                new InProcessHnswShard<MyDocument>(
                    name: $"shard-{i}",
                    index,
                    persistencePath: $"data/shard-{i}.hnsw",
                    valueCodec: myDocumentCodec));
        }

        // Why oversample per shard?
        // Suppose the caller requests ten results: k: 10
        // Each shard could return ten candidates.
        // Because HNSW is approximate, however, asking each shard for more candidates may improve the final merged recall:
        // shardOversamplingFactor: 2
        // Each shard then returns up to twenty candidates, after which the coordinator chooses the global ten.
        // Oversampling improves recall at the cost of:
        // - more work on each shard,
        // - larger network responses for remote shards,
        // - more merge work.
        //
        // Values between 1 and 4 are common starting points for benchmarking.

        await using var shardedIndex =
            new ShardedHnswIndex<MyDocument>(
                shards,
                router: new StableHashShardRouter(),
                maximumConcurrentShardSearches: 4,
                shardOversamplingFactor: 2,
                failureMode:
                    ShardFailureMode.ReturnPartialResults);

        // Adding documents
        float[] embedding = GetEmbedding();

        var document = new MyDocument(
            DocumentId: "document-123",
            Title: "Understanding vector search");

        // Persist the returned ShardedNodeId alongside the application document
        // so later deletion does not need to recompute its location.
        ShardedNodeId nodeId =
            await shardedIndex.AddAsync(
                routingKey: document.DocumentId,
                value: document,
                vector: embedding);

        Console.WriteLine(
            $"Stored in shard {nodeId.ShardIndex}, " +
            $"local node {nodeId.LocalNodeId}.");

        // Searching all shards
        float[] queryEmbedding = GetQueryEmbedding();

        ShardedSearchResponse<MyDocument> response =
            await shardedIndex.SearchAsync(
                queryEmbedding,
                k: 10,
                efSearch: 150);

        foreach (ShardedSearchResult<MyDocument> result
                 in response.Results)
        {
            Console.WriteLine(
                $"{result.Value.Title} " +
                $"distance={result.Distance:F4} " +
                $"shard={result.Id.ShardIndex}");
        }

        if (response.IsPartial)
        {
            Console.WriteLine(
                "Some shards failed: " +
                string.Join(", ", response.FailedShards));
        }

        // Deleting a sharded node
        // The shard identifier is necessary because local node ID 42 may exist independently in every shard.
        bool deleted = await shardedIndex.DeleteAsync(nodeId);
    }


    [TestMethod]
    public async Task TestLoadingPersistedShards()
    {
        // Loading persisted shards
        // Each shard has its own persistence file:
        // data /
        // ├─ shard-0.hnsw
        // ├─ shard-1.hnsw
        // ├─ shard-2.hnsw
        // └─ shard-3.hnsw

        const int dimensions = 5; // 768;
        const int shardCount = 4;

        IHnswValueCodec<MyDocument> myDocumentCodec =
            new JsonValueCodec<MyDocument>(
                ApplicationJsonContext.Default.MyDocument);

        var loadedShards = new List<IHnswShard<MyDocument>>();

        for (int i = 0; i < shardCount; i++)
        {
            string path = $"data/shard-{i}.hnsw";

            HnswIndex<MyDocument> index =
                File.Exists(path)
                    ? HnswIndex<MyDocument>.Load(
                        path,
                        new NormalizedCosineDistanceWithVector(),
                        UnitLengthVectorPreprocessor.Instance,
                        myDocumentCodec)
                    : new HnswIndex<MyDocument>(
                        dimensions,
                        new NormalizedCosineDistanceWithVector(),
                        new HnswOptions
                        {
                            RandomSeed = 10_000 + i
                        },
                        UnitLengthVectorPreprocessor.Instance);

            loadedShards.Add(
                new InProcessHnswShard<MyDocument>(
                    $"shard-{i}",
                    index,
                    path,
                    myDocumentCodec));


        }
    }
}
