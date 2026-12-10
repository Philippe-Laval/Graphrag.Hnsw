using GraphRag.Hnsw5.Distances;

namespace GraphRag.Hnsw5.Tests;

[TestClass]
public sealed class HnswIndexFindValueTest
{
    private sealed record Doc(string Id, string Title);

    private sealed class DocIdComparer : IEqualityComparer<Doc>
    {
        public bool Equals(Doc? x, Doc? y) =>
            ReferenceEquals(x, y) || (x is not null && y is not null && x.Id == y.Id);

        public int GetHashCode(Doc obj) => obj.Id.GetHashCode();
    }

    private class Doc2
    {
        public string Id { get; set; } = string.Empty;
        public string Title { get; set; } = string.Empty;
        
        public Doc2(string id, string title)
        {
            Id = id;
            Title = title;
        }

        public override bool Equals(object? obj)
        {
            if (obj is not Doc2 other)
                return false;
            return Id == other.Id && Title == other.Title;
        }

        public override int GetHashCode() => HashCode.Combine(Id, Title);
    }

    private sealed class Doc2IdComparer : IEqualityComparer<Doc2>
    {
        public bool Equals(Doc2? x, Doc2? y) =>
            ReferenceEquals(x, y) || (x is not null && y is not null && x.Id == y.Id);

        public int GetHashCode(Doc2 obj) => obj.Id.GetHashCode();
    }

    private static HnswIndex<T> CreateIndex<T>() =>
        new(3, new CosineDistance(), new HnswOptions { M = 16, EfConstruction = 200, DefaultEfSearch = 80, RandomSeed = 12345 });

    private static HnswIndex<string> CreatePopulatedIndex()
    {
        var index = CreateIndex<string>();
        index.Add("red", [1f, 0f, 0f]);
        index.Add("green", [0f, 1f, 0f]);
        index.Add("blue", [0f, 0f, 1f]);
        return index;
    }

    private static HnswIndex<Doc> CreatePopulatedIndex2()
    {
        var index = CreateIndex<Doc>();
        index.Add(new Doc("a", "First"), [1f, 0f, 0f]);
        index.Add(new Doc("b", "Second"), [0f, 1f, 0f]);
        index.Add(new Doc("c", "Third"), [0f, 0f, 1f]);
        return index;
    }

    [TestMethod]
    public void TryFindValue_ExistingValue_ReturnsItsNodeId()
    {
        using var index = CreatePopulatedIndex();
        Assert.IsTrue(index.TryFindValue("green", out int nodeId));
        Assert.AreEqual(1, nodeId);
    }

    [TestMethod]
    public void TryFindValue_MissingValue_ReturnsFalseAndMinusOne()
    {
        using var index = CreatePopulatedIndex();
        Assert.IsFalse(index.TryFindValue("purple", out int nodeId));
        Assert.AreEqual(-1, nodeId);
    }

    [TestMethod]
    public void TryFindValue_EmptyIndex_ReturnsFalse()
    {
        using var index = CreateIndex<string>();
        Assert.IsFalse(index.TryFindValue("red", out int nodeId));
        Assert.AreEqual(-1, nodeId);
    }

    [TestMethod]
    public void TryFindValue_DuplicateValues_ReturnsFirstNode()
    {
        using var index = CreateIndex<string>();
        index.Add("dup", [1f, 0f, 0f]);
        index.Add("other", [0f, 1f, 0f]);
        index.Add("dup", [0f, 0f, 1f]);
        Assert.IsTrue(index.TryFindValue("dup", out int nodeId));
        Assert.AreEqual(0, nodeId);
    }

    [TestMethod]
    public void TryFindValue_DefaultComparer_IsCaseSensitive()
    {
        using var index = CreatePopulatedIndex();
        Assert.IsFalse(index.TryFindValue("RED", out _));
    }

    [TestMethod]
    public void TryFindValue_CustomComparer_IsUsed()
    {
        using var index = CreatePopulatedIndex();
        Assert.IsTrue(index.TryFindValue("BLUE", out int nodeId, StringComparer.OrdinalIgnoreCase));
        Assert.AreEqual(2, nodeId);
    }

    [TestMethod]
    public void TryFindValue_RecordValues_UseValueEquality()
    {
        using var index = CreateIndex<Doc>();
        index.Add(new Doc("a", "First"), [1f, 0f, 0f]);
        index.Add(new Doc("b", "Second"), [0f, 1f, 0f]);
        Assert.IsTrue(index.TryFindValue(new Doc("b", "Second"), out int nodeId));
        Assert.AreEqual(1, nodeId);
        Assert.IsFalse(index.TryFindValue(new Doc("b", "Other"), out _));
    }

    [TestMethod]
    public void TryFindValue_Doc2_IdOnlyComparer_IgnoresTitle()
    {
        using var index = CreateIndex<Doc2>();
        index.Add(new Doc2("a", "First"), [1f, 0f, 0f]);
        index.Add(new Doc2("b", "Second"), [0f, 1f, 0f]);
        var probe = new Doc2("b", "Different title");

        Assert.IsFalse(index.TryFindValue(probe, out int defaultNodeId));
        Assert.AreEqual(-1, defaultNodeId);

        Assert.IsTrue(index.TryFindValue(probe, out int nodeId, new Doc2IdComparer()));
        Assert.AreEqual(1, nodeId);
        Assert.IsTrue(index.Contains(probe, new Doc2IdComparer()));
        Assert.IsFalse(index.Contains(new Doc2("c", "First"), new Doc2IdComparer()));
    }

    [TestMethod]
    public void TryFindValue_ClassValues_UseValueEquality()
    {
        using var index = CreateIndex<Doc2>();
        index.Add(new Doc2("a", "First"), [1f, 0f, 0f]);
        index.Add(new Doc2("b", "Second"), [0f, 1f, 0f]);
        Assert.IsTrue(index.TryFindValue(new Doc2("b", "Second"), out int nodeId));
        Assert.AreEqual(1, nodeId);
        Assert.IsFalse(index.TryFindValue(new Doc2("b", "Other"), out _));
    }

    [TestMethod]
    public void TryFindValue_AfterDispose_Throws()
    {
        var index = CreatePopulatedIndex();
        index.Dispose();
        Assert.ThrowsExactly<ObjectDisposedException>(() => index.TryFindValue("red", out _));
    }

    [TestMethod]
    public void Contains_ExistingValue_ReturnsTrue()
    {
        using var index = CreatePopulatedIndex();
        Assert.IsTrue(index.Contains("red"));
        Assert.IsTrue(index.Contains("blue"));
    }

    [TestMethod]
    public void Contains_MissingValue_ReturnsFalse()
    {
        using var index = CreatePopulatedIndex();
        Assert.IsFalse(index.Contains("purple"));
    }

    [TestMethod]
    public void Contains_EmptyIndex_ReturnsFalse()
    {
        using var index = CreateIndex<string>();
        Assert.IsFalse(index.Contains("red"));
    }

    [TestMethod]
    public void Contains_CustomComparer_IsUsed()
    {
        using var index = CreatePopulatedIndex();
        Assert.IsFalse(index.Contains("GREEN"));
        Assert.IsTrue(index.Contains("GREEN", StringComparer.OrdinalIgnoreCase));
    }

    [TestMethod]
    public void Contains_ValueTypes_Work()
    {
        using var index = CreateIndex<int>();
        index.Add(10, [1f, 0f, 0f]);
        index.Add(20, [0f, 1f, 0f]);
        Assert.IsTrue(index.Contains(20));
        Assert.IsFalse(index.Contains(30));
    }

    [TestMethod]
    public void Contains_AfterDispose_Throws()
    {
        var index = CreatePopulatedIndex();
        index.Dispose();
        Assert.ThrowsExactly<ObjectDisposedException>(() => index.Contains("red"));
    }

    [TestMethod]
    public void ChangeValue_ExistingNode_ReplacesValue()
    {
        using var index = CreatePopulatedIndex();

        index.ChangeValue(1, "yellow");

        Assert.IsTrue(index.TryGetValue(1, out string? value));
        Assert.AreEqual("yellow", value);
        Assert.IsTrue(index.Contains("yellow"));
        Assert.IsFalse(index.Contains("green"));
    }

    [TestMethod]
    public void ChangeValue_DoesNotChangeCountOrOtherNodes()
    {
        using var index = CreatePopulatedIndex();

        index.ChangeValue(0, "crimson");

        Assert.AreEqual(3, index.Count);
        Assert.IsTrue(index.TryFindValue("green", out int greenId));
        Assert.AreEqual(1, greenId);
        Assert.IsTrue(index.TryFindValue("blue", out int blueId));
        Assert.AreEqual(2, blueId);
    }

    [TestMethod]
    public void ChangeValue_KeepsVectorAndSearchability()
    {
        using var index = CreatePopulatedIndex();

        index.ChangeValue(2, "navy");

        var results = index.Search([0f, 0f, 1f], 1);

        Assert.AreEqual(1, results.Count);
        Assert.AreEqual(2, results[0].NodeId);
        Assert.AreEqual("navy", results[0].Value);
    }

    [TestMethod]
    public void ChangeValue_KeepsVectorAndSearchability_Doc()
    {
        using var index = CreatePopulatedIndex2();

        index.ChangeValue(2, new Doc("d", "Fourth"));

        var results = index.Search([0f, 0f, 1f], 1);

        Assert.AreEqual(1, results.Count);
        Assert.AreEqual(2, results[0].NodeId);
        Assert.AreEqual("d", results[0].Value.Id);
        Assert.AreEqual("Fourth", results[0].Value.Title);
    }

    [TestMethod]
    [DataRow(-1)]
    [DataRow(3)]
    [DataRow(100)]
    public void ChangeValue_OutOfRangeNodeId_Throws(int nodeId)
    {
        using var index = CreatePopulatedIndex();

        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => index.ChangeValue(nodeId, "x"));
    }

    [TestMethod]
    public void ChangeValue_EmptyIndex_Throws()
    {
        using var index = CreateIndex<string>();

        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => index.ChangeValue(0, "x"));
    }

    [TestMethod]
    public void ChangeValue_AfterDispose_Throws()
    {
        var index = CreatePopulatedIndex();
        index.Dispose();

        Assert.ThrowsExactly<ObjectDisposedException>(() => index.ChangeValue(0, "x"));
    }
}
