using GraphRag.Hnsw6.Benchmarks;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests;

[TestClass]
public sealed class BenchmarkTest
{
    [TestMethod]
    public async Task TestBenchmark()
    {
        //const int dimensions = 768;
        //const int datasetSize = 100_000;
        //const int queryCount = 1_000;
        const int k = 10;

        IReadOnlyList<float[]> dataset =
            LoadDatasetVectors();

        IReadOnlyList<float[]> queries =
            LoadRepresentativeQueryVectors();

        IDistanceMetric distanceMetric =
            new NormalizedCosineDistanceWithVector();

        IVectorPreprocessor vectorPreprocessor =
            UnitLengthVectorPreprocessor.Instance;

        Console.WriteLine("Computing exact ground truth...");

        var exactIndex = new ExactVectorIndex(
            dataset,
            distanceMetric,
            vectorPreprocessor);

        IReadOnlyList<BenchmarkQuery> groundTruth =
            BenchmarkGroundTruth.Create(
                exactIndex,
                queries,
                k);

        var benchmark = new HnswRecallBenchmark(
            dataset,
            groundTruth,
            distanceMetric,
            vectorPreprocessor,
            k,
            warmupQueryCount: 50,
            randomSeed: 42);

        IReadOnlyList<HnswBenchmarkConfiguration>
            configurations = HnswConfigurationGrid.Create(
                mValues: [8, 16, 24, 32],
                efConstructionValues: [100, 200, 400],
                efSearchValues: [20, 40, 80, 120, 200]);

        foreach (HnswBenchmarkConfiguration configuration
                 in configurations)
        {
            Console.WriteLine(
                $"Testing {configuration}...");

            HnswBenchmarkResult result =
                benchmark.Run(configuration);

            Console.WriteLine(result);
        }

        // Store all results
        IReadOnlyList<HnswBenchmarkResult> results =
                benchmark.RunAll(configurations);

        HnswBenchmarkResult? selected =
            HnswBenchmarkSelection.SelectFastest(
                results,
                minimumMeanRecall: 0.95,
                minimumWorstCaseRecall: 0.80);

        if (selected is null)
        {
            Console.WriteLine(
                "No configuration met the recall requirement.");
        }
        else
        {
            Console.WriteLine(
                $"Selected: {selected}");
        }

        // Write results to CSV file
        HnswBenchmarkCsv.Write(
            "hnsw-benchmark.csv",
            results);
    }

    private IReadOnlyList<float[]> LoadRepresentativeQueryVectors()
    {
        throw new NotImplementedException();
    }

    private IReadOnlyList<float[]> LoadDatasetVectors()
    {
        throw new NotImplementedException();
    }
}
