using GraphRag.Hnsw6.Benchmarks;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests.Benchmarks;

[TestClass]
public sealed class HnswRecallBenchmarkTest
{
    private const int Dimensions = 8;

    private static readonly IDistanceMetric Metric = new NormalizedCosineDistanceWithVector();
    private static readonly IVectorPreprocessor Preprocessor = UnitLengthVectorPreprocessor.Instance;

    private static float[][] RandomVectors(int count, int seed)
    {
        var random = new Random(seed);

        return Enumerable.Range(0, count)
            .Select(_ => Enumerable.Range(0, Dimensions).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray())
            .ToArray();
    }

    private static (float[][] Dataset, IReadOnlyList<BenchmarkQuery> Queries) CreateData(int datasetSize = 300, int queryCount = 20, int k = 5)
    {
        float[][] dataset = RandomVectors(datasetSize, 1);
        var exact = new ExactVectorIndex(dataset, Metric, Preprocessor);

        return (dataset, BenchmarkGroundTruth.Create(exact, RandomVectors(queryCount, 2), k));
    }

    [TestMethod]
    public void Constructor_InvalidArguments_Throw()
    {
        var (dataset, queries) = CreateData();

        Assert.ThrowsExactly<ArgumentNullException>(() => new HnswRecallBenchmark(null!, queries, Metric, Preprocessor, 5));
        Assert.ThrowsExactly<ArgumentNullException>(() => new HnswRecallBenchmark(dataset, null!, Metric, Preprocessor, 5));
        Assert.ThrowsExactly<ArgumentNullException>(() => new HnswRecallBenchmark(dataset, queries, null!, Preprocessor, 5));
        Assert.ThrowsExactly<ArgumentNullException>(() => new HnswRecallBenchmark(dataset, queries, Metric, null!, 5));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 0));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 5, warmupQueryCount: -1));
    }

    [TestMethod]
    public void Constructor_EmptyDatasetOrQueries_Throw()
    {
        var (dataset, queries) = CreateData();

        Assert.ThrowsExactly<ArgumentException>(() => new HnswRecallBenchmark([], queries, Metric, Preprocessor, 5));
        Assert.ThrowsExactly<ArgumentException>(() => new HnswRecallBenchmark(dataset, [], Metric, Preprocessor, 5));
        Assert.ThrowsExactly<ArgumentException>(() => new HnswRecallBenchmark([[]], queries, Metric, Preprocessor, 5));
    }

    [TestMethod]
    public void Constructor_InconsistentDatasetDimensions_Throws()
    {
        var (_, queries) = CreateData();

        Assert.ThrowsExactly<ArgumentException>(() =>
            new HnswRecallBenchmark([new float[Dimensions], new float[Dimensions + 1]], queries, Metric, Preprocessor, 5));
    }

    [TestMethod]
    public void Run_NullConfiguration_Throws()
    {
        var (dataset, queries) = CreateData();
        var benchmark = new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 5);

        Assert.ThrowsExactly<ArgumentNullException>(() => benchmark.Run(null!));
    }

    [TestMethod]
    [DataRow(1, 100, 10)]
    [DataRow(16, 8, 10)]
    [DataRow(16, 100, 0)]
    public void Run_InvalidConfiguration_Throws(int m, int efConstruction, int efSearch)
    {
        var (dataset, queries) = CreateData();
        var benchmark = new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 5);

        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            benchmark.Run(new HnswBenchmarkConfiguration(m, efConstruction, efSearch)));
    }

    [TestMethod]
    public void Run_ReportsConsistentMetrics()
    {
        var (dataset, queries) = CreateData();
        var benchmark = new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 5, warmupQueryCount: 5);
        var configuration = new HnswBenchmarkConfiguration(16, 200, 100);

        HnswBenchmarkResult result = benchmark.Run(configuration);

        Assert.AreEqual(configuration, result.Configuration);
        Assert.AreEqual(300, result.DatasetSize);
        Assert.AreEqual(20, result.QueryCount);
        Assert.AreEqual(5, result.K);
        Assert.IsGreaterThan(0.8, result.MeanRecall);
        Assert.IsLessThanOrEqualTo(1.0, result.MeanRecall);
        Assert.IsLessThanOrEqualTo(result.MeanRecall, result.MinimumRecall);
        Assert.IsGreaterThanOrEqualTo(0.0, result.MinimumRecall);
        Assert.IsLessThanOrEqualTo(result.P95LatencyMilliseconds, result.MedianLatencyMilliseconds);
        Assert.IsLessThanOrEqualTo(result.P99LatencyMilliseconds, result.P95LatencyMilliseconds);
        Assert.IsGreaterThan(0.0, result.QueriesPerSecond);
        Assert.IsGreaterThan(TimeSpan.Zero, result.ConstructionTime);
        Assert.IsGreaterThanOrEqualTo(0L, result.ApproximateManagedBytes);
    }

    [TestMethod]
    public void Run_HighEfSearchOnSmallDataset_ReachesPerfectRecall()
    {
        var (dataset, queries) = CreateData(datasetSize: 50, queryCount: 10);
        var benchmark = new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 5, warmupQueryCount: 0);

        HnswBenchmarkResult result = benchmark.Run(new HnswBenchmarkConfiguration(16, 200, 200));

        Assert.AreEqual(1.0, result.MeanRecall, 1e-9);
    }

    [TestMethod]
    public void Run_WarmupLargerThanQueryCount_IsAccepted()
    {
        var (dataset, queries) = CreateData(queryCount: 3);
        var benchmark = new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 5, warmupQueryCount: 100);

        Assert.AreEqual(3, benchmark.Run(new HnswBenchmarkConfiguration(8, 100, 50)).QueryCount);
    }

    [TestMethod]
    public void RunAll_ReturnsOneResultPerConfigurationInOrder()
    {
        var (dataset, queries) = CreateData(datasetSize: 100, queryCount: 5);
        var benchmark = new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 5, warmupQueryCount: 0);
        var configurations = HnswConfigurationGrid.Create([8, 16], [100], [20, 50]);

        var results = benchmark.RunAll(configurations);

        Assert.HasCount(configurations.Count, results);
        CollectionAssert.AreEqual(configurations.ToArray(), results.Select(r => r.Configuration).ToArray());
    }

    [TestMethod]
    public void RunAll_NullConfigurations_Throws()
    {
        var (dataset, queries) = CreateData();
        var benchmark = new HnswRecallBenchmark(dataset, queries, Metric, Preprocessor, 5);

        Assert.ThrowsExactly<ArgumentNullException>(() => benchmark.RunAll(null!));
    }
}
