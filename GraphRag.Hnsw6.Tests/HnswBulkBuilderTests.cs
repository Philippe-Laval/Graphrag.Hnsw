using GraphRag.Hnsw6.Codecs;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests;

[TestClass]
public sealed class HnswBulkBuilderTests
{
    [TestMethod]
    public async Task TestAddingDocuments()
    {
        IHnswValueCodec<MyDocument> codec =
            new JsonValueCodec<MyDocument>(
                ApplicationJsonContext.Default.MyDocument);

        var options = new HnswOptions
        {
            M = 16,
            EfConstruction = 300,
            DefaultEfSearch = 100,
            RandomSeed = 42
        };

        HnswBulkBuilder.Build(
            destinationPath: "data/documents.hnsw",
            dimensions: 768,
            documents: LoadDocumentsAndEmbeddings(),
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            vectorPreprocessor:
                UnitLengthVectorPreprocessor.Instance,
            valueCodec: codec,
            options: options,
            progress: count =>
                Console.WriteLine($"Indexed {count:N0} documents."));
    }

    [TestMethod]
    public async Task PublishAfterBuilding()
    {
        // After building the index, you can publish it to a production store.
        // For example, you can copy the file to a shared location or cloud storage.
        // Then, in your production code, you can open the index using CrashSafeHnswStore<T>.
        string sourcePath = "data/documents.hnsw";
        string destinationPath = "production/documents.hnsw";
        File.Copy(sourcePath, destinationPath, overwrite: true);
        Console.WriteLine($"Published index to {destinationPath}");

        string versionedPath =
            $"data/documents-{DateTime.UtcNow:yyyyMMddHHmmss}.hnsw";

        IHnswValueCodec<MyDocument> codec =
            new JsonValueCodec<MyDocument>(
                ApplicationJsonContext.Default.MyDocument);

        var options = new HnswOptions
        {
            M = 16,
            EfConstruction = 300,
            DefaultEfSearch = 100,
            RandomSeed = 42
        };

        HnswBulkBuilder.Build(
            versionedPath,
            dimensions: 768,
            documents: LoadDocumentsAndEmbeddings(),
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            vectorPreprocessor:
                UnitLengthVectorPreprocessor.Instance,
            valueCodec: codec,
            options: options);

        // Validate it before publishing
        var testQueryEmbedding = new float[768]; // Replace with a real embedding for testing

        using (HnswIndex<MyDocument> validationIndex =
           HnswIndex<MyDocument>.Load(
               versionedPath,
               new NormalizedCosineDistanceWithVector(),
               UnitLengthVectorPreprocessor.Instance,
               codec))
        {
            Console.WriteLine(
                $"Validated {validationIndex.ActiveCount:N0} documents.");

            IReadOnlyList<HnswSearchResult<MyDocument>> results =
                validationIndex.Search(
                    testQueryEmbedding,
                    k: 10);

            if (results.Count == 0)
            {
                throw new InvalidOperationException(
                    "The validation query returned no results.");
            }
        }

        // Then atomically promote it
        HnswBulkBuilder.PublishSnapshot(
                versionedPath,
                "data/documents.hnsw");

        // Open it for production
        await using var store =
            CrashSafeHnswStore<MyDocument>.OpenOrCreate(
                snapshotPath: "data/documents.hnsw",
                dimensions: 768,
                distanceMetric:
                    new NormalizedCosineDistanceWithVector(),
                vectorPreprocessor:
                    UnitLengthVectorPreprocessor.Instance,
                valueCodec: codec,
                options: options);

        // At this point, the workload can be mostly reads,
        // with occasional writes (additions, deletions, restorations).
        var queryEmbedding = new float[768]; // Replace with a real embedding for querying

        IReadOnlyList <HnswSearchResult<MyDocument>> result2s =
            store.Search(
                queryEmbedding,
                k: 10,
                efSearch: 100);
    }


    private IEnumerable<(MyDocument Value, float[] Vector)> LoadDocumentsAndEmbeddings()
    {
        throw new NotImplementedException();
    }

    private static IEnumerable<(MyDocument Value, float[] Vector)> LoadDocumentsAndEmbeddingsFromDatabase()
    {
        // The input could be streamed from a database or file
        // This avoids keeping all input documents in memory at once.
        foreach (DatabaseRecord record in ReadDatabaseRecords())
        {
            yield return (
                new MyDocument(
                    record.DocumentId,
                    record.Title),
                record.Embedding);
        }
    }

    private static IEnumerable<DatabaseRecord> ReadDatabaseRecords()
    {
        throw new NotImplementedException();
    }

    private sealed record DatabaseRecord(string DocumentId, string Title, float[] Embedding);
}


