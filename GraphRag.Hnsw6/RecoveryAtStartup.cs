using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6;

public class RecoveryAtStartup
{
    /// <summary>
    /// Resolve the path to the primary file, and if it does not exist, check for a backup file.
    /// If a backup file exists, rename it to the primary file.
    /// This ensures that the system can recover from a previous failure by using the backup file if necessary.
    /// </summary>
    /// <param name="primaryPath"></param>
    /// <returns>Use the resolved path before OpenOrCreate</returns>
    /// <exception cref="ArgumentException"></exception>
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

        if (File.Exists(fullPrimary))
        {
            return fullPrimary;
        }

        if (File.Exists(backupPath))
        {
            File.Move(
                backupPath,
                fullPrimary);

            return fullPrimary;
        }

        return fullPrimary;
    }
}
