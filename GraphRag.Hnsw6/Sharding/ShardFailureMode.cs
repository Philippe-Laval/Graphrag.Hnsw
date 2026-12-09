using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Sharding;

/// <summary>
/// When shards run in separate processes, one may be temporarily unavailable. 
/// Define whether a search should fail completely or return partial results.
/// </summary>
public enum ShardFailureMode
{
    FailFast,
    ReturnPartialResults
}
