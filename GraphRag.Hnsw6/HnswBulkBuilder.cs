using GraphRag.Hnsw6.Interfaces;
using System;
using System.Collections.Generic;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Text;

/*
Recommended production workflow :

Export documents and embeddings
        ↓
Partition into shards
        ↓
Build each HNSW index offline
        ↓
Save each snapshot once
        ↓
Load and run validation queries
        ↓
Run recall benchmark
        ↓
Atomically publish snapshots
        ↓
Start or reload production readers

For the initial build, set EfConstruction higher than you might for continuous ingestion 
because build latency matters less than graph quality:

new HnswOptions
{
    M = 16,
    EfConstruction = 300,
    DefaultEfSearch = 100
}

The exact values should come from your recall benchmark. The central principle is: construct once, validate once, persist once, then serve many reads.
*/

namespace GraphRag.Hnsw6;

/// <summary>
/// Offline bulk builder for creating an HNSW index from a collection of documents and their corresponding vectors.
/// 
/// For a large initial build, do not call CrashSafeHnswStore<T>.AddAsync for every document.
/// That would clone and persist the entire index for each insertion.
//
/// The best pattern is:
/// - Build a plain HnswIndex<T> offline.
/// - Add all documents directly.
/// - Save one final snapshot.
/// - Open that snapshot through CrashSafeHnswStore<T> for production reads.
/// - Use copy-on-write batches only for later incremental updates.
/// </summary>
public static class HnswBulkBuilder
{
    public static HnswIndex<T> Build<T>(
        string destinationPath,
        int dimensions,
        IEnumerable<(T Value, float[] Vector)> documents,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        IHnswValueCodec<T> valueCodec,
        HnswOptions options,
        Action<int>? progress = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(destinationPath);
        ArgumentNullException.ThrowIfNull(documents);
        ArgumentNullException.ThrowIfNull(distanceMetric);
        ArgumentNullException.ThrowIfNull(vectorPreprocessor);
        ArgumentNullException.ThrowIfNull(valueCodec);
        ArgumentNullException.ThrowIfNull(options);

        using var index = new HnswIndex<T>(
            dimensions,
            distanceMetric,
            options,
            vectorPreprocessor);

        int count = 0;

        foreach ((T value, float[] vector) in documents)
        {
            index.Add(value, vector);

            count++;

            if (count % 10_000 == 0)
            {
                progress?.Invoke(count);
            }
        }

        index.Save(destinationPath, valueCodec);

        progress?.Invoke(count);

        return index;
    }

    /// <summary>
    /// For sharded indexes.
    /// Build each shard independently. This is the easiest way to parallelize the initial build.
    /// 
    /// Each individual HNSW index should generally be built by one writer, 
    /// but separate shards can be constructed concurrently.
    /// </summary>
    /// <typeparam name="T"></typeparam>
    /// <param name="shardCount"></param>
    /// <param name="dimensions"></param>
    /// <param name="shardDocuments"></param>
    /// <param name="pathFactory"></param>
    /// <param name="distanceMetric"></param>
    /// <param name="vectorPreprocessor"></param>
    /// <param name="valueCodec"></param>
    /// <param name="optionsFactory"></param>
    /// <param name="cancellationToken"></param>
    /// <returns></returns>
    /// <exception cref="ArgumentException"></exception>
    public static async Task BuildShardsAsync<T>(
        int shardCount,
        int dimensions,
        IReadOnlyList<IEnumerable<(T Value, float[] Vector)>> shardDocuments,
        Func<int, string> pathFactory,
        IDistanceMetric distanceMetric,
        IVectorPreprocessor vectorPreprocessor,
        IHnswValueCodec<T> valueCodec,
        Func<int, HnswOptions> optionsFactory,
        CancellationToken cancellationToken = default)
    {
        if (shardDocuments.Count != shardCount)
        {
            throw new ArgumentException(
                "One document sequence is required per shard.",
                nameof(shardDocuments));
        }

        await Parallel.ForEachAsync(
            Enumerable.Range(0, shardCount),
            new ParallelOptions
            {
                MaxDegreeOfParallelism =
                    Math.Min(
                        shardCount,
                        Environment.ProcessorCount),
                CancellationToken = cancellationToken
            },
            (shardIndex, _) =>
            {
                HnswBulkBuilder.Build(
                    pathFactory(shardIndex),
                    dimensions,
                    shardDocuments[shardIndex],
                    distanceMetric,
                    vectorPreprocessor,
                    valueCodec,
                    optionsFactory(shardIndex));

                return ValueTask.CompletedTask;
            });
    }

    /// <summary>
    /// 
    /// Ce code garantit la durabilité des données dans un scénario de déploiement critique,
    /// typique pour une base de données HNSW qui doit être publiée de manière fiable.
    ///
    /// </summary>
    /// <param name="builtPath"></param>
    /// <param name="productionPath"></param>
    /// <exception cref="ArgumentException"></exception>
    public static void PublishSnapshot(
        string builtPath,
        string productionPath)
    {
        string fullProductionPath =
            Path.GetFullPath(productionPath);

        string? directory =
            Path.GetDirectoryName(fullProductionPath);

        if (string.IsNullOrEmpty(directory))
        {
            throw new ArgumentException(
                "Production path must have a parent directory.",
                nameof(productionPath));
        }

        Directory.CreateDirectory(directory);

        string stagingPath = Path.Combine(
            directory,
            $".{Path.GetFileName(productionPath)}." +
            $"{Guid.NewGuid():N}.staging");

        File.Copy(
            builtPath,
            stagingPath,
            overwrite: false);

        /*
         L'intérêt du stream.Flush(flushToDisk: true)
         Ce pattern garantit que les données sont physiquement écrites sur le disque 
         avant de procéder aux opérations de fichier critiques qui suivent. 
        Voici pourquoi c'est important dans ce contexte :

        1. Synchronisation du cache système
        Après File.Copy(), les données peuvent encore être dans le cache du système de fichiers 
        ou dans les buffers du système d'exploitation. 
        Le Flush(flushToDisk: true) force l'écriture physique sur le disque.

        2. Garantie de durabilité avant l'opération atomique
        Les lignes suivantes effectuent soit :
        •	File.Replace() - une opération atomique qui remplace le fichier de production
        •	File.Move() - déplace le fichier staging vers la production
        Si le fichier staging n'est pas complètement écrit sur le disque 
        et qu'un crash système survient pendant Replace() ou Move(), vous pourriez perdre des données.

        3. FileShare.None garantit l'exclusivité
        Le FileShare.None assure qu'aucun autre processus ne peut accéder au fichier pendant le flush, 
        créant une fenêtre sûre pour la synchronisation.
         */

        using (var stream = new FileStream(
                   stagingPath,
                   FileMode.Open,
                   FileAccess.ReadWrite,
                   FileShare.None))
        {
            stream.Flush(flushToDisk: true);
        }

        if (File.Exists(fullProductionPath))
        {
            string backupPath =
                fullProductionPath + ".backup";

            File.Replace(
                stagingPath,
                fullProductionPath,
                backupPath,
                ignoreMetadataErrors: false);
        }
        else
        {
            File.Move(
                stagingPath,
                fullProductionPath);
        }
    }
}