using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw6.Benchmarks;

/// <summary>
/// Use a small value stored in the HNSW index so the search result directly identifies the source vector
/// </summary>
/// <param name="VectorId"></param>
public readonly record struct BenchmarkDocument(int VectorId);
