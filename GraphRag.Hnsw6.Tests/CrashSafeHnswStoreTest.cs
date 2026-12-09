using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests;

[TestClass]
public sealed class CrashSafeHnswStoreTest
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
        IHnswValueCodec<MyDocument> codec =
            new JsonValueCodec<MyDocument>(
                ApplicationJsonContext.Default.MyDocument);

        await using var store =
            CrashSafeHnswStore<MyDocument>.OpenOrCreate(
                snapshotPath: "data/documents.hnsw",
                dimensions: 5, // 768,
                distanceMetric:
                    new NormalizedCosineDistanceWithVector(),
                vectorPreprocessor:
                    UnitLengthVectorPreprocessor.Instance,
                valueCodec: codec,
                options: new HnswOptions
                {
                    M = 16,
                    EfConstruction = 200,
                    DefaultEfSearch = 100,
                    RandomSeed = 42
                });

        // Insert one document
        var document = new MyDocument(
                DocumentId: "document-123",
                Title: "Copy-on-write HNSW snapshots",
                Category: "Test");

        var embedding = GetEmbedding();

        int nodeId = await store.AddAsync(
            document,
            embedding);

        // Searches continue using the previously published snapshot while the next snapshot is being constructed

        var queryEmbedding = GetQueryEmbedding();

        IReadOnlyList<HnswSearchResult<MyDocument>> results =
            store.Search(
                queryEmbedding,
                k: 10,
                efSearch: 100);

        // Batch insertion
        // Cloning the whole index for every vector is generally too expensive. Batch many mutations into a single snapshot:

        var embedding1 = GetEmbedding();
        var embedding2 = GetEmbedding();
        var embedding3 = GetEmbedding();

        var pendingDocuments =
            new List<(MyDocument Document, float[] Embedding)>
            {
                (
                    new MyDocument("doc-1", "First"),
                    embedding1
                ),
                (
                    new MyDocument("doc-2", "Second"),
                    embedding2
                ),
                (
                    new MyDocument("doc-3", "Third"),
                    embedding3
                )
            };

        // The entire batch is visible at once. If any insertion or persistence operation fails, none of the batch is published.

        // The batch is applied atomically, and the index is cloned only once for the entire batch.
        await store.ApplyBatchAsync(
            index =>
            {
                foreach (var item in pendingDocuments)
                {
                    index.Add(
                        item.Document,
                        item.Embedding);
                }
            });



    }
}
