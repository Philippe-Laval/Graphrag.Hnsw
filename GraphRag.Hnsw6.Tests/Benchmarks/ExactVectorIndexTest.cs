using GraphRag.Hnsw6.Benchmarks;
using GraphRag.Hnsw6.Distances;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests.Benchmarks;

[TestClass]
public sealed class ExactVectorIndexTest
{
    private static ExactVectorIndex Create(params float[][] vectors) =>
        new(vectors, new NormalizedCosineDistanceWithVector(), UnitLengthVectorPreprocessor.Instance);

    private static readonly float[][] Axes =
    [
        [1f, 0f],
        [0f, 1f],
        [1f, 1f],
        [-1f, 0f]
    ];

    [TestMethod]
    public void Constructor_InvalidArguments_Throw()
    {
        var metric = new NormalizedCosineDistanceWithVector();
        var preprocessor = UnitLengthVectorPreprocessor.Instance;

        Assert.ThrowsExactly<ArgumentNullException>(() => new ExactVectorIndex(null!, metric, preprocessor));
        Assert.ThrowsExactly<ArgumentNullException>(() => new ExactVectorIndex(Axes, null!, preprocessor));
        Assert.ThrowsExactly<ArgumentNullException>(() => new ExactVectorIndex(Axes, metric, null!));
        Assert.ThrowsExactly<ArgumentException>(() => new ExactVectorIndex([], metric, preprocessor));
        Assert.ThrowsExactly<ArgumentException>(() => new ExactVectorIndex([[]], metric, preprocessor));
    }

    [TestMethod]
    public void Constructor_InconsistentDimensions_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() => Create([1f, 0f], [1f, 0f, 0f]));
    }

    [TestMethod]
    public void Constructor_NonFiniteComponent_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() => Create([1f, float.NaN]));
        Assert.ThrowsExactly<ArgumentException>(() => Create([1f, float.PositiveInfinity]));
    }

    [TestMethod]
    public void Count_ReturnsNumberOfVectors()
    {
        Assert.AreEqual(4, Create(Axes).Count);
    }

    [TestMethod]
    public void Search_ReturnsNearestFirst()
    {
        var results = Create(Axes).Search(new float[] { 1f, 0f }, 3);

        Assert.HasCount(3, results);
        CollectionAssert.AreEqual(new[] { 0, 2, 1 }, results.Select(r => r.VectorId).ToArray());
        Assert.AreEqual(0f, results[0].Distance, 1e-5f);
        Assert.IsLessThanOrEqualTo(results[2].Distance, results[1].Distance);
    }

    [TestMethod]
    public void Search_KLargerThanCount_ReturnsAllVectors()
    {
        var results = Create(Axes).Search(new float[] { 1f, 0f }, 100);

        Assert.HasCount(4, results);
        Assert.AreEqual(3, results[^1].VectorId);
    }

    [TestMethod]
    public void Search_NormalizesQueryAndDoesNotModifyIt()
    {
        var query = new float[] { 10f, 0f };

        var results = Create(Axes).Search(query, 1);

        Assert.AreEqual(0, results[0].VectorId);
        CollectionAssert.AreEqual(new[] { 10f, 0f }, query);
    }

    [TestMethod]
    public void Search_DoesNotModifySourceVectors()
    {
        var source = new float[] { 3f, 4f };

        _ = Create(source);

        CollectionAssert.AreEqual(new[] { 3f, 4f }, source);
    }

    [TestMethod]
    public void Search_EqualDistances_AreOrderedByVectorId()
    {
        var index = Create([1f, 0f], [1f, 0f], [1f, 0f]);

        var results = index.Search(new float[] { 1f, 0f }, 3);

        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, results.Select(r => r.VectorId).ToArray());
    }

    [TestMethod]
    public void Search_InvalidArguments_Throw()
    {
        var index = Create(Axes);

        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => index.Search(new float[] { 1f, 0f }, 0));
        Assert.ThrowsExactly<ArgumentException>(() => index.Search(new float[] { 1f, 0f, 0f }, 1));
        Assert.ThrowsExactly<ArgumentException>(() => index.Search(new float[] { float.NaN, 0f }, 1));
    }

    [TestMethod]
    public void Search_MatchesBruteForceOnRandomData()
    {
        var random = new Random(7);
        var vectors = Enumerable.Range(0, 200)
            .Select(_ => Enumerable.Range(0, 8).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray())
            .ToArray();
        var query = Enumerable.Range(0, 8).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();

        var index = Create(vectors);
        var results = index.Search(query, 5);

        var metric = new NormalizedCosineDistanceWithVector();
        float[] preparedQuery = query.ToArray();
        UnitLengthVectorPreprocessor.Instance.Process(preparedQuery);

        int[] expected = vectors
            .Select((v, id) =>
            {
                float[] prepared = v.ToArray();
                UnitLengthVectorPreprocessor.Instance.Process(prepared);
                return (id, distance: metric.Distance(preparedQuery, prepared));
            })
            .OrderBy(x => x.distance)
            .ThenBy(x => x.id)
            .Take(5)
            .Select(x => x.id)
            .ToArray();

        CollectionAssert.AreEqual(expected, results.Select(r => r.VectorId).ToArray());
    }
}
