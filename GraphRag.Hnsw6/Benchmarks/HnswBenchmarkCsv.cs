using System;
using System.Collections.Generic;
using System.Text;
using System.Globalization;

namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Provides functionality to write HNSW benchmark results to a CSV file.
/// </summary>
/// <remarks>Writes a fixed header and one row per result using invariant-culture numeric formatting and UTF-8
/// encoding without a BOM.</remarks>
public static class HnswBenchmarkCsv
{
    public static void Write(
        string path,
        IEnumerable<HnswBenchmarkResult> results)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(results);

        using var writer = new StreamWriter(
            path,
            append: false,
            new UTF8Encoding(
                encoderShouldEmitUTF8Identifier: false));

        // Write the CSV header
        writer.WriteLine(
            "M,EfConstruction,EfSearch," +
            "DatasetSize,QueryCount,K," +
            "MeanRecall,MinimumRecall," +
            "MeanLatencyMs,P50LatencyMs," +
            "P95LatencyMs,P99LatencyMs," +
            "QueriesPerSecond,ConstructionSeconds," +
            "ApproximateManagedBytes");

        // Write each benchmark result as a CSV row
        foreach (HnswBenchmarkResult result in results)
        {
            HnswBenchmarkConfiguration configuration =
                result.Configuration;

            writer.WriteLine(
                string.Join(
                    ',',
                    configuration.M,
                    configuration.EfConstruction,
                    configuration.EfSearch,
                    result.DatasetSize,
                    result.QueryCount,
                    result.K,
                    Format(result.MeanRecall),
                    Format(result.MinimumRecall),
                    Format(result.MeanLatencyMilliseconds),
                    Format(result.MedianLatencyMilliseconds),
                    Format(result.P95LatencyMilliseconds),
                    Format(result.P99LatencyMilliseconds),
                    Format(result.QueriesPerSecond),
                    Format(result.ConstructionTime.TotalSeconds),
                    result.ApproximateManagedBytes));
        }
    }

    private static string Format(double value) =>
        value.ToString(
            "G17",
            CultureInfo.InvariantCulture);
}