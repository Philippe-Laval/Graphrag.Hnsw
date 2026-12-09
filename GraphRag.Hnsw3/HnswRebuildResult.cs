using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw3
{
    public sealed record HnswRebuildResult<T>(
       HnswIndex<T> Index,
       IReadOnlyDictionary<int, int> NodeIdMap);
}
