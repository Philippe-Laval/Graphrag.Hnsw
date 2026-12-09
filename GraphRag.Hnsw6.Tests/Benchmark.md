Interpreting the parameters

M

Higher M generally means:

more edges per node,
greater memory use,
slower insertion,
potentially better recall,
potentially more distance calculations per search.

Common values to test are:
[8, 16, 24, 32, 48]

EfConstruction

Higher EfConstruction generally means:

slower index construction,
better neighbor selection during insertion,
higher-quality graph,
potentially better recall at the same efSearch.

Common values:
[100, 200, 400, 800]

efSearch

Higher efSearch generally means:

more candidates evaluated per query,
higher query latency,
higher recall,
no change to persisted graph structure.

Common values:
[20, 40, 80, 120, 200, 400]

Because efSearch does not require rebuilding the index, an optimized benchmark can build once for each (M, EfConstruction) pair and test multiple efSearch values against that same index.

Important benchmarking practices

Use query vectors representative of actual production traffic. Random synthetic vectors may produce very different recall characteristics.

Keep the exact search and HNSW index consistent:

Same distance metric
Same vector normalization
Same dataset
Same exclusion/filtering rules
Same value of k

Run benchmarks in Release mode without a debugger:

dotnet run -c Release

For more reliable latency results, run each configuration in a separate process. This reduces interference from previous configurations, retained memory, JIT state, and garbage collection.

Also consider measuring two forms of accuracy:

Recall@K: whether the correct neighbors were found.
Distance ratio: how far the approximate results are from the exact result distances.

Recall is usually the primary metric for selecting HNSW parameters.