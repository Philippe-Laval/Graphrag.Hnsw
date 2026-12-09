using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6
{
    public sealed record HnswRebuildResult<T>(
       HnswIndex<T> Index,
       IReadOnlyDictionary<int, int> NodeIdMap);
}
