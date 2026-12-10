using GraphRag.Hnsw6.Interfaces;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

// The managed-memory value is only an approximation.
// It is useful for comparing configurations in the same process,
// but it is not a complete measurement of process working set.

/// <summary>
/// HNSW benchmark runner
/// </summary>
public sealed class HnswRecallBenchmark
{
    private readonly IReadOnlyList<float[]> _dataset;
    private readonly IReadOnlyList<BenchmarkQuery> _queries;
    private readonly IDistanceMetric _distanceMetric;
    private readonly IVectorPreprocessor _vectorPreprocessor;
    private readonly int _dimensions;
    private readonly int _k;
    private readonly int _warmupQueryCount;
    private readonly int _randomSeed;

    public HnswRecallBenchmark(
        IReadOnlyList<float[]> dataset,
        IReadOnlyList<BenchmarkQuery> queries,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        int k,
        int warmupQueryCount = 25,
        int randomSeed = 42)
    {
        ArgumentNullException.ThrowIfNull(dataset);
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentNullException.ThrowIfNull(distanceMetric);
        ArgumentNullException.ThrowIfNull(vectorPreprocessor);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);
        ArgumentOutOfRangeException.ThrowIfNegative(warmupQueryCount);

        if (dataset.Count == 0)
        {
            throw new ArgumentException(
                "The dataset must not be empty.",
                nameof(dataset));
        }

        if (queries.Count == 0)
        {
            throw new ArgumentException(
                "At least one query is required.",
                nameof(queries));
        }

        _dimensions = dataset[0].Length;

        if (_dimensions == 0)
        {
            throw new ArgumentException(
                "Vectors must not be empty.",
                nameof(dataset));
        }

        for (int i = 0; i < dataset.Count; i++)
        {
            if (dataset[i].Length != _dimensions)
            {
                throw new ArgumentException(
                    $"Dataset vector {i} has the wrong dimensions.",
                    nameof(dataset));
            }
        }

        _dataset = dataset;
        _queries = queries;
        _distanceMetric = distanceMetric;
        _vectorPreprocessor = vectorPreprocessor;
        _k = k;
        _warmupQueryCount = warmupQueryCount;
        _randomSeed = randomSeed;
    }

    public HnswBenchmarkResult Run(
        HnswBenchmarkConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);

        ValidateConfiguration(configuration);

        ForceFullGarbageCollection();
        long memoryBefore = GC.GetTotalMemory(forceFullCollection: true);

        var constructionStopwatch = Stopwatch.StartNew();

        using var index =
            new HnswIndex<BenchmarkDocument>(
                _dimensions,
                _distanceMetric,
                new HnswOptions
                {
                    M = configuration.M,
                    EfConstruction =
                        configuration.EfConstruction,
                    DefaultEfSearch =
                        configuration.EfSearch,
                    RandomSeed = _randomSeed
                },
                _vectorPreprocessor);

        for (int vectorId = 0;
             vectorId < _dataset.Count;
             vectorId++)
        {
            index.Add(
                new BenchmarkDocument(vectorId),
                _dataset[vectorId]);
        }

        constructionStopwatch.Stop();

        long memoryAfter =
            GC.GetTotalMemory(forceFullCollection: true);

        long approximateManagedBytes =
            Math.Max(0, memoryAfter - memoryBefore);

        WarmUp(index, configuration.EfSearch);

        var recalls =
            new double[_queries.Count];

        var latencies =
            new double[_queries.Count];

        var totalSearchStopwatch =
            Stopwatch.StartNew();

        for (int queryIndex = 0;
             queryIndex < _queries.Count;
             queryIndex++)
        {
            BenchmarkQuery query =
                _queries[queryIndex];

            long started = Stopwatch.GetTimestamp();

            IReadOnlyList<HnswSearchResult<BenchmarkDocument>>
                approximateResults = index.Search(
                    query.Vector,
                    _k,
                    configuration.EfSearch);

            long finished = Stopwatch.GetTimestamp();

            latencies[queryIndex] =
                Stopwatch.GetElapsedTime(
                    started,
                    finished).TotalMilliseconds;

            recalls[queryIndex] =
                RecallCalculator.RecallAtK(
                    query.ExactResults,
                    approximateResults,
                    _k);
        }

        totalSearchStopwatch.Stop();

        Array.Sort(latencies);

        double totalSeconds =
            totalSearchStopwatch.Elapsed.TotalSeconds;

        return new HnswBenchmarkResult(
            configuration,
            DatasetSize: _dataset.Count,
            QueryCount: _queries.Count,
            K: _k,
            MeanRecall: recalls.Average(),
            MinimumRecall: recalls.Min(),
            MedianLatencyMilliseconds:
                Percentile(latencies, 0.50),
            P95LatencyMilliseconds:
                Percentile(latencies, 0.95),
            P99LatencyMilliseconds:
                Percentile(latencies, 0.99),
            MeanLatencyMilliseconds:
                latencies.Average(),
            QueriesPerSecond:
                totalSeconds > 0
                    ? _queries.Count / totalSeconds
                    : double.PositiveInfinity,
            ConstructionTime:
                constructionStopwatch.Elapsed,
            ApproximateManagedBytes:
                approximateManagedBytes);
    }

    public IReadOnlyList<HnswBenchmarkResult> RunAll(
        IEnumerable<HnswBenchmarkConfiguration>
            configurations)
    {
        ArgumentNullException.ThrowIfNull(configurations);

        var results =
            new List<HnswBenchmarkResult>();

        foreach (HnswBenchmarkConfiguration configuration
                 in configurations)
        {
            Console.WriteLine($"Testing {configuration}...");

            HnswBenchmarkResult result = Run(configuration);
            results.Add(result);
        }

        return results;
    }

    private void WarmUp(
        HnswIndex<BenchmarkDocument> index,
        int efSearch)
    {
        int warmupCount = Math.Min(
            _warmupQueryCount,
            _queries.Count);

        for (int i = 0; i < warmupCount; i++)
        {
            _ = index.Search(
                _queries[i].Vector,
                _k,
                efSearch);
        }
    }

    private static void ValidateConfiguration(
        HnswBenchmarkConfiguration configuration)
    {
        if (configuration.M < 2)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "M must be at least 2.");
        }

        if (configuration.EfConstruction <
            configuration.M)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "EfConstruction must be at least M.");
        }

        if (configuration.EfSearch <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(configuration),
                "EfSearch must be positive.");
        }
    }

    private static double Percentile(
        IReadOnlyList<double> sortedValues,
        double percentile)
    {
        if (sortedValues.Count == 0)
        {
            return 0;
        }

        if (sortedValues.Count == 1)
        {
            return sortedValues[0];
        }

        double position =
            percentile * (sortedValues.Count - 1);

        int lowerIndex = (int)Math.Floor(position);
        int upperIndex = (int)Math.Ceiling(position);

        if (lowerIndex == upperIndex)
        {
            return sortedValues[lowerIndex];
        }

        double fraction = position - lowerIndex;

        return sortedValues[lowerIndex] +
            ((sortedValues[upperIndex] -
              sortedValues[lowerIndex]) * fraction);
    }

    private static void ForceFullGarbageCollection()
    {
        GC.Collect(
            GC.MaxGeneration,
            GCCollectionMode.Forced,
            blocking: true,
            compacting: true);

        GC.WaitForPendingFinalizers();

        GC.Collect(
            GC.MaxGeneration,
            GCCollectionMode.Forced,
            blocking: true,
            compacting: true);
    }
}
