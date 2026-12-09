rebuild policy usage

if (index.ShouldRebuild(
        deletedRatioThreshold: 0.20,
        minimumDeletedNodes: 10_000))
{
    HnswRebuildResult<MyDocument> result =
        index.Rebuild();

    HnswIndex<MyDocument> compactedIndex =
        result.Index;

    IReadOnlyDictionary<int, int> changedIds =
        result.NodeIdMap;
}