using System;
using System.Collections.Generic;
using System.Text;
using GraphRag.Hnsw6.Wal;

namespace GraphRag.Hnsw6;

public class RecoveryAtStartup
{
    /// <summary>
    /// Resolve the path to the primary file, and if it does not exist, check for a backup file.
    /// If a backup file exists, rename it to the primary file.
    /// This ensures that the system can recover from a previous failure by using the backup file if necessary.
    /// </summary>
    /// <param name="primaryPath">The path to the primary snapshot file.</param>
    /// <returns>Use the resolved path before OpenOrCreate</returns>
    /// <exception cref="ArgumentException">Thrown when the primaryPath has no parent directory.</exception>
    public static string ResolveSnapshotPath(string primaryPath)
    {
        string fullPrimary =
            Path.GetFullPath(primaryPath);

        string directory =
            Path.GetDirectoryName(fullPrimary)
            ?? throw new ArgumentException(
                "The path has no parent directory.",
                nameof(primaryPath));

        string backupPath = Path.Combine(
            directory,
            $".{Path.GetFileName(fullPrimary)}.backup");

        // If the primary file exists, return it. 
        if (File.Exists(fullPrimary))
        {
            return fullPrimary;
        }

        // If the primary file does not exist, but a backup file exists, rename the backup to the primary.
        if (File.Exists(backupPath))
        {
            File.Move(
                backupPath,
                fullPrimary);

            return fullPrimary;
        }

        return fullPrimary;
    }

    /// <summary>
    /// Resolves the snapshot (primary, or .backup fallback) and, when a write-ahead log is configured,
    /// validates and repairs it before the store is opened.
    /// A torn tail (truncated or bad-CRC final record, or an uncommitted final batch) is truncated and reported
    /// through <see cref="WalRecoveryResult.TruncatedBytes"/>. Corruption in the middle of the log throws
    /// <see cref="InvalidDataException"/> instead of silently dropping data.
    /// Replay itself still happens in <c>CrashSafeHnswStore.OpenOrCreate</c> and is state-based (idempotent),
    /// since the snapshot format does not store a last applied LSN.
    /// </summary>
    /// <param name="primaryPath">Path of the primary snapshot.</param>
    /// <param name="walOptions">WAL options; when null only the snapshot is resolved.</param>
    /// <param name="loadLimits">Defensive limits used to decode WAL records.</param>
    /// <returns>The resolved snapshot path and a report of what the WAL recovery did.</returns>
    public static WalRecoveryResult ResolveSnapshotPath(
        string primaryPath,
        WalOptions? walOptions,
        HnswLoadLimits? loadLimits = null)
    {
        string snapshotPath = ResolveSnapshotPath(primaryPath);

        if (walOptions is null)
        {
            return new WalRecoveryResult(snapshotPath, 0, 0);
        }

        string walDirectory = walOptions.Directory ?? snapshotPath + ".wal";
        long sizeBefore = GetSegmentsLength(walDirectory);

        using HnswWriteAheadLog wal = HnswWriteAheadLog.Open(
            walDirectory,
            walOptions,
            loadLimits ?? new HnswLoadLimits(),
            out List<WalRecord> committed);

        long sizeAfter = GetSegmentsLength(walDirectory);

        return new WalRecoveryResult(
            snapshotPath,
            committed.Count,
            Math.Max(0, sizeBefore - sizeAfter));
    }

    /// <summary>
    /// Calculates the combined length of the WAL log files in a directory.
    /// </summary>
    /// <param name="directory">The directory containing the WAL log files.</param>
    /// <returns>The total length, in bytes, of the files matching the <c>wal-*.log</c> pattern; or 0 if the directory does not
    /// exist.</returns>
    private static long GetSegmentsLength(string directory) =>
        Directory.Exists(directory)
            ? Directory.GetFiles(directory, "wal-*.log").Sum(path => new FileInfo(path).Length)
            : 0;
}

/// <summary>
/// Outcome of <see cref="RecoveryAtStartup.ResolveSnapshotPath(string, WalOptions?, HnswLoadLimits?)"/>.
/// </summary>
/// <param name="SnapshotPath">Resolved snapshot path.</param>
/// <param name="CommittedRecords">Committed WAL records found (to be replayed at open).</param>
/// <param name="TruncatedBytes">Bytes dropped from a torn tail; greater than zero means a warning should be logged.</param>
public sealed record WalRecoveryResult(string SnapshotPath, int CommittedRecords, long TruncatedBytes)
{
    public bool TailWasTruncated => TruncatedBytes > 0;
}
