using GraphRag.Hnsw4.Codecs;
using GraphRag.Hnsw4.Distances;
using GraphRag.Hnsw4.VectorPreprocessors;

namespace GraphRag.Hnsw4.Tests;

[TestClass]
public sealed class HnswIndexTest
{
    private static readonly HnswOptions Options = new()
    {
        M = 16,
        EfConstruction = 200,
        DefaultEfSearch = 80,
        RandomSeed = 12345
    };

    private static HnswIndex<string> CreateIndex() =>
        new(3, new CosineDistance(), Options);

    // Returns the index plus the ids of red, orange and green.
    private static (HnswIndex<string> Index, int Red, int Orange, int Green) CreateColorIndex()
    {
        var index = CreateIndex();

        int red = index.Add("red", [1.0f, 0.0f, 0.0f]);
        int orange = index.Add("orange", [0.9f, 0.2f, 0.0f]);
        int green = index.Add("green", [0.0f, 1.0f, 0.0f]);

        return (index, red, orange, green);
    }

    private static string NewTempPath() =>
        Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".hnsw");

    private static List<float[]> CreateRandomVectors(int count, int dimensions, int seed)
    {
        var random = new Random(seed);
        var vectors = new List<float[]>(count);

        for (int i = 0; i < count; i++)
        {
            var vector = new float[dimensions];

            for (int d = 0; d < dimensions; d++)
            {
                vector[d] = (float)(random.NextDouble() * 2 - 1);
            }

            vectors.Add(vector);
        }

        return vectors;
    }

    // ---------------------------------------------------------------- Delete

    [TestMethod]
    public void Delete_UpdatesCounts()
    {
        var (index, _, orange, _) = CreateColorIndex();
        using var disposable = index;

        Assert.IsTrue(index.Delete(orange));

        Assert.AreEqual(3, index.Count);
        Assert.AreEqual(2, index.ActiveCount);
        Assert.AreEqual(1, index.DeletedCount);
        Assert.AreEqual(1.0 / 3.0, index.DeletedRatio, 1e-9);
    }

    [TestMethod]
    public void Delete_Twice_ReturnsFalseAndKeepsCounts()
    {
        var (index, _, orange, _) = CreateColorIndex();
        using var disposable = index;

        Assert.IsTrue(index.Delete(orange));
        Assert.IsFalse(index.Delete(orange));

        Assert.AreEqual(1, index.DeletedCount);
        Assert.AreEqual(2, index.ActiveCount);
    }

    [TestMethod]
    [DataRow(-1)]
    [DataRow(3)]
    [DataRow(int.MaxValue)]
    public void Delete_UnknownId_ReturnsFalse(int nodeId)
    {
        var (index, _, _, _) = CreateColorIndex();
        using var disposable = index;

        Assert.IsFalse(index.Delete(nodeId));
        Assert.AreEqual(0, index.DeletedCount);
    }

    [TestMethod]
    public void IsDeleted_ReflectsState_AndThrowsForUnknownId()
    {
        var (index, red, orange, _) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);

        Assert.IsTrue(index.IsDeleted(orange));
        Assert.IsFalse(index.IsDeleted(red));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => index.IsDeleted(99));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => index.IsDeleted(-1));
    }

    [TestMethod]
    public void Search_DoesNotReturnDeletedNodes()
    {
        var (index, red, orange, green) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);

        var results = index.Search([1.0f, 0.1f, 0.0f], k: 3);

        Assert.HasCount(2, results);
        Assert.AreEqual(red, results[0].NodeId);
        Assert.AreEqual(green, results[1].NodeId);
        Assert.IsFalse(results.Any(r => r.Value == "orange"));
    }

    [TestMethod]
    public void Search_AllNodesDeleted_ReturnsEmpty()
    {
        var (index, red, orange, green) = CreateColorIndex();
        using var disposable = index;

        index.Delete(red);
        index.Delete(orange);
        index.Delete(green);

        Assert.IsEmpty(index.Search([1f, 0f, 0f], k: 3));
        Assert.AreEqual(0, index.ActiveCount);
    }

    [TestMethod]
    public void TryGetValue_And_TryGetVector_HonorIncludeDeleted()
    {
        var (index, _, orange, _) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);

        Assert.IsFalse(index.TryGetValue(orange, out _));
        Assert.IsFalse(index.TryGetVector(orange, out _));

        Assert.IsTrue(index.TryGetValue(orange, out string? value, includeDeleted: true));
        Assert.AreEqual("orange", value);

        Assert.IsTrue(index.TryGetVector(orange, out float[]? vector, includeDeleted: true));
        CollectionAssert.AreEqual(new[] { 0.9f, 0.2f, 0.0f }, vector);
    }

    [TestMethod]
    public void Add_AfterDelete_AssignsNewId_AndStillSearchable()
    {
        var (index, _, orange, _) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);
        int blue = index.Add("blue", [0f, 0f, 1f]);

        Assert.AreEqual(3, blue);
        Assert.AreEqual(4, index.Count);
        Assert.AreEqual(3, index.ActiveCount);
        Assert.AreEqual("blue", index.Search([0f, 0f, 1f], k: 1)[0].Value);
    }

    // --------------------------------------------------------------- Restore

    [TestMethod]
    public void Restore_MakesNodeVisibleAgain()
    {
        var (index, _, orange, _) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);

        Assert.IsTrue(index.Restore(orange));

        Assert.IsFalse(index.IsDeleted(orange));
        Assert.AreEqual(3, index.ActiveCount);
        Assert.AreEqual(0, index.DeletedCount);
        Assert.IsTrue(index.Search([1.0f, 0.1f, 0.0f], k: 3).Any(r => r.NodeId == orange));
    }

    [TestMethod]
    public void Restore_NotDeletedOrUnknown_ReturnsFalse()
    {
        var (index, red, _, _) = CreateColorIndex();
        using var disposable = index;

        Assert.IsFalse(index.Restore(red));
        Assert.IsFalse(index.Restore(-1));
        Assert.IsFalse(index.Restore(42));
        Assert.AreEqual(3, index.ActiveCount);
    }

    // --------------------------------------------------------- ShouldRebuild

    [TestMethod]
    public void ShouldRebuild_RespectsThresholdAndMinimum()
    {
        var (index, red, orange, _) = CreateColorIndex();
        using var disposable = index;

        Assert.IsFalse(index.ShouldRebuild(deletedRatioThreshold: 0.2, minimumDeletedNodes: 1));

        index.Delete(orange);

        Assert.IsTrue(index.ShouldRebuild(deletedRatioThreshold: 0.2, minimumDeletedNodes: 1));
        Assert.IsFalse(index.ShouldRebuild(deletedRatioThreshold: 0.5, minimumDeletedNodes: 1));
        Assert.IsFalse(index.ShouldRebuild(deletedRatioThreshold: 0.2, minimumDeletedNodes: 2));
        // Default minimum (1000) is not reached.
        Assert.IsFalse(index.ShouldRebuild());

        index.Delete(red);

        Assert.IsTrue(index.ShouldRebuild(deletedRatioThreshold: 0.5, minimumDeletedNodes: 2));
    }

    [TestMethod]
    public void ShouldRebuild_EmptyIndex_ReturnsFalse()
    {
        using var index = CreateIndex();

        Assert.IsFalse(index.ShouldRebuild(deletedRatioThreshold: 0.1, minimumDeletedNodes: 0));
        Assert.AreEqual(0.0, index.DeletedRatio);
    }

    [TestMethod]
    [DataRow(0.0, 1)]
    [DataRow(-0.1, 1)]
    [DataRow(1.1, 1)]
    [DataRow(0.5, -1)]
    public void ShouldRebuild_InvalidArguments_Throws(double ratio, int minimum)
    {
        using var index = CreateIndex();

        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
            index.ShouldRebuild(ratio, minimum));
    }

    // --------------------------------------------------------------- Rebuild

    [TestMethod]
    public void TestRebuild()
    {
        var (index, red, orange, green) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);

        HnswRebuildResult<string> rebuild = index.Rebuild();
        using HnswIndex<string> compacted = rebuild.Index;

        Assert.AreEqual(2, compacted.Count);
        Assert.AreEqual(2, compacted.ActiveCount);
        Assert.AreEqual(0, compacted.DeletedCount);

        Assert.HasCount(2, rebuild.NodeIdMap);
        Assert.IsFalse(rebuild.NodeIdMap.ContainsKey(orange));

        // Ids are dense and keep the insertion order of the surviving nodes.
        Assert.AreEqual(0, rebuild.NodeIdMap[red]);
        Assert.AreEqual(1, rebuild.NodeIdMap[green]);

        Assert.IsTrue(compacted.TryGetValue(rebuild.NodeIdMap[red], out string? redValue));
        Assert.AreEqual("red", redValue);
        Assert.IsTrue(compacted.TryGetValue(rebuild.NodeIdMap[green], out string? greenValue));
        Assert.AreEqual("green", greenValue);
    }

    [TestMethod]
    public void Rebuild_DoesNotModifySourceIndex()
    {
        var (index, _, orange, _) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);

        using var compacted = index.Rebuild().Index;

        Assert.AreEqual(3, index.Count);
        Assert.AreEqual(1, index.DeletedCount);
        Assert.IsTrue(index.IsDeleted(orange));
    }

    [TestMethod]
    public void Rebuild_PreservesVectors_AndSearchResults()
    {
        var (index, red, orange, green) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);
        var before = index.Search([1.0f, 0.1f, 0.0f], k: 2);

        var rebuild = index.Rebuild();
        using var compacted = rebuild.Index;
        var after = compacted.Search([1.0f, 0.1f, 0.0f], k: 2);

        CollectionAssert.AreEqual(
            before.Select(r => r.Value).ToArray(),
            after.Select(r => r.Value).ToArray());

        Assert.IsTrue(compacted.TryGetVector(rebuild.NodeIdMap[green], out float[]? vector));
        CollectionAssert.AreEqual(new[] { 0.0f, 1.0f, 0.0f }, vector);
        Assert.AreEqual(rebuild.NodeIdMap[red], after[0].NodeId);
    }

    [TestMethod]
    public void Rebuild_WithoutDeletions_KeepsAllNodes()
    {
        var (index, red, orange, green) = CreateColorIndex();
        using var disposable = index;

        var rebuild = index.Rebuild();
        using var compacted = rebuild.Index;

        Assert.AreEqual(3, compacted.Count);
        Assert.AreEqual(0, rebuild.NodeIdMap[red]);
        Assert.AreEqual(1, rebuild.NodeIdMap[orange]);
        Assert.AreEqual(2, rebuild.NodeIdMap[green]);
    }

    [TestMethod]
    public void Rebuild_AllDeleted_ReturnsEmptyIndex()
    {
        var (index, red, orange, green) = CreateColorIndex();
        using var disposable = index;

        index.Delete(red);
        index.Delete(orange);
        index.Delete(green);

        var rebuild = index.Rebuild();
        using var compacted = rebuild.Index;

        Assert.AreEqual(0, compacted.Count);
        Assert.IsEmpty(rebuild.NodeIdMap);
        Assert.IsEmpty(compacted.Search([1f, 0f, 0f], k: 1));
    }

    [TestMethod]
    public void Rebuild_KeepsDimensions_AndIsUsable()
    {
        var (index, _, orange, _) = CreateColorIndex();
        using var disposable = index;

        index.Delete(orange);

        using var compacted = index.Rebuild(randomSeed: 7).Index;

        Assert.AreEqual(3, compacted.Dimensions);
        Assert.AreEqual(2, compacted.Add("blue", [0f, 0f, 1f]));
    }

    [TestMethod]
    public void Rebuild_AfterDispose_Throws()
    {
        var index = CreateIndex();
        index.Dispose();

        Assert.ThrowsExactly<ObjectDisposedException>(() => index.Rebuild());
    }

    [TestMethod]
    public void Rebuild_LargeIndex_RemovesOnlyDeletedNodes()
    {
        var vectors = CreateRandomVectors(count: 300, dimensions: 8, seed: 11);

        using var index = new HnswIndex<int>(8, new CosineDistance(), Options);

        for (int i = 0; i < vectors.Count; i++)
        {
            index.Add(i, vectors[i]);
        }

        for (int i = 0; i < vectors.Count; i += 3)
        {
            index.Delete(i);
        }

        var rebuild = index.Rebuild();
        using var compacted = rebuild.Index;

        Assert.AreEqual(index.ActiveCount, compacted.Count);
        Assert.AreEqual(0, compacted.DeletedCount);

        foreach (var (oldId, newId) in rebuild.NodeIdMap)
        {
            Assert.IsFalse(index.IsDeleted(oldId));
            Assert.IsTrue(compacted.TryGetValue(newId, out int value));
            Assert.AreEqual(oldId, value);
        }
    }

    // ------------------------------------------------- Distance metrics with vectors

    private static void AddColors(HnswIndex<string> index)
    {
        index.Add("red", [1.0f, 0.0f, 0.0f]);
        index.Add("green", [0.0f, 1.0f, 0.0f]);
        index.Add("blue", [0.0f, 0.0f, 1.0f]);
        index.Add("orange", [0.9f, 0.2f, 0.0f]);
    }

    private static void AssertRedThenOrange(IReadOnlyList<HnswSearchResult<string>> results)
    {
        Assert.HasCount(2, results);
        Assert.AreEqual("red", results[0].Value);
        Assert.AreEqual("orange", results[1].Value);
    }

    [TestMethod]
    public void TestSquaredEuclideanDistance()
    {
        // The vectors do not need to be preprocessed to have unit length.
        using var index = new HnswIndex<string>(
            dimensions: 3,
            distanceMetric: new SquaredEuclideanDistanceWithVector(),
            Options);

        AddColors(index);

        AssertRedThenOrange(index.Search(query: [1.0f, 0.1f, 0.0f], k: 2, efSearch: 100));
    }

    [TestMethod]
    public void TestNormalizedCosineDistance()
    {
        // The vectors must be preprocessed to have unit length.
        using var index = new HnswIndex<string>(
            dimensions: 3,
            distanceMetric: new NormalizedCosineDistanceWithVector(),
            Options,
            vectorPreprocessor: UnitLengthVectorPreprocessor.Instance);

        AddColors(index);

        AssertRedThenOrange(index.Search(query: [1.0f, 0.1f, 0.0f], k: 2, efSearch: 100));
    }

    [TestMethod]
    public void TestCosineDistanceWithVector()
    {
        // The vectors do not need to be preprocessed to have unit length.
        using var index = new HnswIndex<string>(
            dimensions: 3,
            distanceMetric: new CosineDistanceWithVector(),
            Options,
            vectorPreprocessor: null);

        AddColors(index);

        AssertRedThenOrange(index.Search(query: [1.0f, 0.1f, 0.0f], k: 2, efSearch: 100));
    }

    [TestMethod]
    public void TestSaveAndLoad_version3()
    {
        var metric = new NormalizedCosineDistanceWithVector();
        var preprocessor = UnitLengthVectorPreprocessor.Instance;
        var codec = new Utf8StringValueCodec();
        string path = NewTempPath();

        try
        {
            using (var index = new HnswIndex<string>(
                dimensions: 3,
                distanceMetric: metric,
                options: Options,
                vectorPreprocessor: preprocessor))
            {
                AddColors(index);
                index.Save(path, codec);
            }

            using HnswIndex<string> loaded = HnswIndex<string>.Load(path, metric, preprocessor, codec);

            Assert.AreEqual(4, loaded.Count);
            AssertRedThenOrange(loaded.Search(query: [1.0f, 0.1f, 0.0f], k: 2, efSearch: 100));
        }
        finally
        {
            File.Delete(path);
        }
    }

    // ------------------------------------------------- Recommended configuration

    /// <summary>
    /// Verifies that the recommended production configuration
    /// (<see cref="UnitLengthVectorPreprocessor"/> + <see cref="NormalizedCosineDistanceWithVector"/>)
    /// returns the same neighbors as the reference configuration
    /// (<see cref="NoOpVectorPreprocessor"/> + <see cref="CosineDistance"/>).
    /// The recommended configuration is better for production because it gives identical
    /// results while avoiding the recomputation of vector norms at every distance evaluation.
    /// </summary>
    [TestMethod]
    public void RecommendedConfiguration_MatchesReferenceCosineResults()
    {
        const int dimensions = 16;
        var vectors = CreateRandomVectors(200, dimensions, seed: 42);

        using var reference = new HnswIndex<int>(dimensions, new CosineDistance(), Options);
        using var recommended = new HnswIndex<int>(
            dimensions,
            new NormalizedCosineDistanceWithVector(),
            Options,
            UnitLengthVectorPreprocessor.Instance);

        for (int i = 0; i < vectors.Count; i++)
        {
            reference.Add(i, vectors[i]);
            recommended.Add(i, vectors[i]);
        }

        foreach (var query in CreateRandomVectors(10, dimensions, seed: 7))
        {
            var expected = reference.Search(query, k: 5);
            var actual = recommended.Search(query, k: 5);

            Assert.HasCount(expected.Count, actual);
            CollectionAssert.AreEqual(
                expected.Select(r => r.Value).ToArray(),
                actual.Select(r => r.Value).ToArray());
        }
    }

    // ------------------------------------------------------------ Save / Load

    [TestMethod]
    public void TestSaveAndLoad()
    {
        var codec = new Utf8StringValueCodec();
        string path = NewTempPath();

        try
        {
            int orangeId;

            using (var index = CreateIndex())
            {
                index.Add("red", [1.0f, 0.0f, 0.0f]);
                index.Add("green", [0.0f, 1.0f, 0.0f]);
                orangeId = index.Add("orange", [0.9f, 0.2f, 0.0f]);

                index.Delete(orangeId);
                index.Save(path, codec);
            }

            using var loaded = HnswIndex<string>.Load(
                path,
                distanceMetric: new CosineDistance(),
                vectorPreprocessor: NoOpVectorPreprocessor.Instance,
                valueCodec: codec);

            Assert.AreEqual(3, loaded.Count);
            Assert.AreEqual(2, loaded.ActiveCount);
            Assert.AreEqual(1, loaded.DeletedCount);
            Assert.IsTrue(loaded.IsDeleted(orangeId));

            var results = loaded.Search(query: [1.0f, 0.1f, 0.0f], k: 3);

            Assert.HasCount(2, results);
            Assert.AreEqual("red", results[0].Value);
            Assert.AreEqual("green", results[1].Value);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [TestMethod]
    public void SaveAndLoad_Stream_PreservesDeletedStateAndVectors()
    {
        var codec = new Utf8StringValueCodec();
        var (index, red, orange, green) = CreateColorIndex();

        using var stream = new MemoryStream();

        using (index)
        {
            index.Delete(orange);
            index.Save(stream, codec, leaveOpen: true);
        }

        stream.Position = 0;
        using var loaded = HnswIndex<string>.Load(stream, new CosineDistance(), NoOpVectorPreprocessor.Instance, codec);

        Assert.IsFalse(loaded.IsDeleted(red));
        Assert.IsTrue(loaded.IsDeleted(orange));
        Assert.IsFalse(loaded.IsDeleted(green));

        Assert.IsTrue(loaded.TryGetVector(orange, out float[]? vector, includeDeleted: true));
        CollectionAssert.AreEqual(new[] { 0.9f, 0.2f, 0.0f }, vector);
    }

    [TestMethod]
    public void Load_DeletedNodeCanBeRestored()
    {
        var codec = new Utf8StringValueCodec();
        var (index, _, orange, _) = CreateColorIndex();

        using var stream = new MemoryStream();

        using (index)
        {
            index.Delete(orange);
            index.Save(stream, codec, leaveOpen: true);
        }

        stream.Position = 0;
        using var loaded = HnswIndex<string>.Load(stream, new CosineDistance(), NoOpVectorPreprocessor.Instance, codec);

        Assert.IsTrue(loaded.Restore(orange));
        Assert.AreEqual(3, loaded.ActiveCount);
        Assert.AreEqual(0, loaded.DeletedCount);
    }

    [TestMethod]
    public void SaveAndLoad_LargeIndex_ProducesSameSearchResults()
    {
        var codec = new Utf8StringValueCodec();
        var vectors = CreateRandomVectors(count: 200, dimensions: 8, seed: 21);

        using var original = new HnswIndex<string>(8, new CosineDistance(), Options);

        for (int i = 0; i < vectors.Count; i++)
        {
            original.Add($"v{i}", vectors[i]);
        }

        for (int i = 0; i < vectors.Count; i += 4)
        {
            original.Delete(i);
        }

        using var stream = new MemoryStream();
        original.Save(stream, codec, leaveOpen: true);
        stream.Position = 0;

        using var loaded = HnswIndex<string>.Load(stream, new CosineDistance(), NoOpVectorPreprocessor.Instance, codec);

        Assert.AreEqual(original.ActiveCount, loaded.ActiveCount);
        Assert.AreEqual(original.DeletedCount, loaded.DeletedCount);

        for (int q = 0; q < 10; q++)
        {
            CollectionAssert.AreEqual(
                original.Search(vectors[q], k: 5).Select(r => r.NodeId).ToArray(),
                loaded.Search(vectors[q], k: 5).Select(r => r.NodeId).ToArray());
        }
    }

    [TestMethod]
    public void Load_InvalidData_ThrowsInvalidDataException()
    {
        using var stream = new MemoryStream(Enumerable.Repeat((byte)0xFF, 64).ToArray());

        Assert.ThrowsExactly<InvalidDataException>(() =>
            HnswIndex<string>.Load(stream, new CosineDistance(), NoOpVectorPreprocessor.Instance, new Utf8StringValueCodec()));
    }

    [TestMethod]
    public void Save_AfterDispose_Throws()
    {
        var index = CreateIndex();
        index.Dispose();

        Assert.ThrowsExactly<ObjectDisposedException>(() =>
            index.Save(new MemoryStream(), new Utf8StringValueCodec()));
    }

    // -------------------------------------------------------------- Disposal

    [TestMethod]
    public void DeleteApi_AfterDispose_ThrowsObjectDisposedException()
    {
        var index = CreateIndex();
        index.Dispose();

        Assert.ThrowsExactly<ObjectDisposedException>(() => index.Delete(0));
        Assert.ThrowsExactly<ObjectDisposedException>(() => index.Restore(0));
        Assert.ThrowsExactly<ObjectDisposedException>(() => index.IsDeleted(0));
        Assert.ThrowsExactly<ObjectDisposedException>(() => _ = index.ActiveCount);
        Assert.ThrowsExactly<ObjectDisposedException>(() => _ = index.DeletedCount);
        Assert.ThrowsExactly<ObjectDisposedException>(() => index.ShouldRebuild());
    }
}
