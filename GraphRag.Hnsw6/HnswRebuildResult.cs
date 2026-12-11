using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6
{
    /// <summary>
    /// Contains a rebuilt HNSW index and the mapping from original node IDs to their corresponding IDs in the rebuilt
    /// index.
    /// </summary>
    /// <typeparam name="T">The type of the vectors stored in the index.</typeparam>
    /// <param name="Index">The rebuilt HNSW index.</param>
    /// <param name="NodeIdMap">A mapping from each original node ID to its corresponding node ID in the rebuilt index.</param>
    public sealed record HnswRebuildResult<T>(
       HnswIndex<T> Index,
       IReadOnlyDictionary<int, int> NodeIdMap);
}
