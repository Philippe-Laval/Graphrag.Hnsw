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

        HnswIndex<MyDocument> index = HnswBulkBuilder.Build<MyDocument>(
            destinationPath: "data/documents.hnsw",
            dimensions: 768,
            documents: LoadDocumentsAndEmbeddings(),
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            vectorPreprocessor: UnitLengthVectorPreprocessor.Instance,
            valueCodec: codec,
            options: options,
            progress: count =>
                Console.WriteLine($"Indexed {count:N0} documents."));

        Assert.IsNotNull(index);
    }

    [TestMethod]
    public async Task PublishAfterBuilding()
    {
        // After building the index, you can publish it to a production store.
        // For example, you can copy the file to a shared location or cloud storage.
        // Then, in your production code, you can open the index using CrashSafeHnswStore<T>.
        string sourcePath = "data/documents.hnsw";
        string destinationPath = "production/documents.hnsw";
        //File.Copy(sourcePath, destinationPath, overwrite: true);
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

        HnswIndex<MyDocument> index = HnswBulkBuilder.Build(
            versionedPath,
            dimensions: 768,
            documents: LoadDocumentsAndEmbeddings(),
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            vectorPreprocessor:
                UnitLengthVectorPreprocessor.Instance,
            valueCodec: codec,
            options: options);

        // Validate it before publishing
        var testQueryEmbedding = CreateVector();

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
        var queryEmbedding = CreateVector();

        IReadOnlyList <HnswSearchResult<MyDocument>> result2s =
            store.Search(
                queryEmbedding,
                k: 10,
                efSearch: 100);

        if (result2s.Count == 0)
        {
            throw new InvalidOperationException(
                "The validation query returned no results.");
        }
    }


    private IEnumerable<(MyDocument Value, float[] Vector)> LoadDocumentsAndEmbeddings()
    {
        // Deterministic synthetic data: the fixed seed makes the tests reproducible.
        const int documentCount = 20;
        const int dimensions = 768;

        var random = new Random(42);

        for (int i = 0; i < documentCount; i++)
        {
            var vector = new float[dimensions];

            for (int d = 0; d < dimensions; d++)
            {
                // Values in [-1, 1); a zero vector is practically impossible with 768 dimensions.
                vector[d] = (float)(random.NextDouble() * 2.0 - 1.0);
            }

            yield return (
                new MyDocument($"document-{i}", $"Title {i}", Category: $"category-{i % 5}"),
                vector);
        }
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
        // Deterministic synthetic data: the fixed seed makes the tests reproducible.
        const int documentCount = 20;
        const int dimensions = 768;

        var random = new Random(42);

        for (int i = 0; i < documentCount; i++)
        {
            var vector = new float[dimensions];

            for (int d = 0; d < dimensions; d++)
            {
                // Values in [-1, 1); a zero vector is practically impossible with 768 dimensions.
                vector[d] = (float)(random.NextDouble() * 2.0 - 1.0);
            }

            yield return (new DatabaseRecord($"document-{i}", $"Title {i}", vector));
        }
    }

    private float[] CreateVector(int dimensions = 768, Random? random = null)
    {
        // Deterministic synthetic data: the fixed seed makes the tests reproducible.
        random ??= new Random(42);

        var vector = new float[dimensions];
        for (int d = 0; d < dimensions; d++)
        {
            // Values in [-1, 1); a zero vector is practically impossible with 768 dimensions.
            vector[d] = (float)(random.NextDouble() * 2.0 - 1.0);
        }
        return vector;
    }

    private sealed record DatabaseRecord(string DocumentId, string Title, float[] Embedding);
}


