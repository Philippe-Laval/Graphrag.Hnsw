using GraphRag.Hnsw.Distances;

namespace GraphRag.Hnsw.Tests
{
    [TestClass]
    public sealed class HnswIndexTest
    {
        [TestMethod]
        public void TestSearch()
        {
            var options = new HnswOptions
            {
                M = 16,
                EfConstruction = 200,
                DefaultEfSearch = 80,
                RandomSeed = 12345
            };

            using var index = new HnswIndex<string>(
                dimensions: 3,
                distanceMetric: new CosineDistance(),
                options);

            index.Add("red", [1.0f, 0.0f, 0.0f]);
            index.Add("green", [0.0f, 1.0f, 0.0f]);
            index.Add("blue", [0.0f, 0.0f, 1.0f]);
            index.Add("orange", [0.9f, 0.2f, 0.0f]);

            IReadOnlyList<HnswSearchResult<string>> results =
                index.Search(
                    query: [1.0f, 0.1f, 0.0f],
                    k: 2,
                    efSearch: 100);

            Assert.HasCount(2, results);
            Assert.AreEqual("red", results[0].Value);
            Assert.AreEqual("orange", results[1].Value);
            Assert.IsLessThanOrEqualTo(results[1].Distance, results[0].Distance);
        }

        [TestMethod]
        public void Constructor_InvalidArguments_Throws()
        {
            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
                new HnswIndex<string>(0, new CosineDistance()));

            Assert.ThrowsExactly<ArgumentNullException>(() =>
                new HnswIndex<string>(3, null!));

            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
                new HnswIndex<string>(3, new CosineDistance(), new HnswOptions { M = 1 }));
        }

        [TestMethod]
        public void NewIndex_IsEmpty_AndSearchReturnsNoResults()
        {
            using var index = CreateIndex();

            Assert.AreEqual(3, index.Dimensions);
            Assert.AreEqual(0, index.Count);
            Assert.IsEmpty(index.Search([1f, 0f, 0f], k: 5));
        }

        [TestMethod]
        public void Add_AssignsSequentialIds_AndIncrementsCount()
        {
            using var index = CreateIndex();

            Assert.AreEqual(0, index.Add("a", [1f, 0f, 0f]));
            Assert.AreEqual(1, index.Add("b", [0f, 1f, 0f]));
            Assert.AreEqual(2, index.Count);
        }

        [TestMethod]
        public void Add_WrongDimensions_Throws()
        {
            using var index = CreateIndex();

            Assert.ThrowsExactly<ArgumentException>(() =>
                index.Add("a", [1f, 0f]));
        }

        [TestMethod]
        public void Add_CopiesVector_SoCallerBufferCanBeReused()
        {
            using var index = CreateIndex();
            float[] buffer = [1f, 0f, 0f];

            int id = index.Add("a", buffer);
            buffer[0] = 99f;

            Assert.IsTrue(index.TryGetVector(id, out float[]? stored));
            CollectionAssert.AreEqual(new[] { 1f, 0f, 0f }, stored);
        }

        [TestMethod]
        public void TryGetValue_And_TryGetVector_ReturnStoredData()
        {
            using var index = CreateIndex();
            int id = index.Add("green", [0f, 1f, 0f]);

            Assert.IsTrue(index.TryGetValue(id, out string? value));
            Assert.AreEqual("green", value);

            Assert.IsTrue(index.TryGetVector(id, out float[]? vector));
            CollectionAssert.AreEqual(new[] { 0f, 1f, 0f }, vector);
        }

        [TestMethod]
        public void TryGetValue_And_TryGetVector_UnknownId_ReturnFalse()
        {
            using var index = CreateIndex();
            index.Add("a", [1f, 0f, 0f]);

            Assert.IsFalse(index.TryGetValue(-1, out _));
            Assert.IsFalse(index.TryGetValue(1, out _));
            Assert.IsFalse(index.TryGetVector(5, out _));
        }

        [TestMethod]
        public void TryGetVector_ReturnsCopy()
        {
            using var index = CreateIndex();
            int id = index.Add("a", [1f, 0f, 0f]);

            Assert.IsTrue(index.TryGetVector(id, out float[]? first));
            first![0] = 42f;

            Assert.IsTrue(index.TryGetVector(id, out float[]? second));
            Assert.AreEqual(1f, second![0]);
        }

        [TestMethod]
        public void Search_ExactMatch_ReturnsZeroDistanceAndNodeId()
        {
            using var index = CreateIndex();
            index.Add("red", [1f, 0f, 0f]);
            int blueId = index.Add("blue", [0f, 0f, 1f]);

            var results = index.Search([0f, 0f, 1f], k: 1);

            Assert.HasCount(1, results);
            Assert.AreEqual(blueId, results[0].NodeId);
            Assert.AreEqual("blue", results[0].Value);
            Assert.AreEqual(0f, results[0].Distance, 1e-5f);
        }

        [TestMethod]
        public void Search_ResultsAreOrderedByIncreasingDistance()
        {
            using var index = CreateIndex();
            index.Add("red", [1f, 0f, 0f]);
            index.Add("green", [0f, 1f, 0f]);
            index.Add("blue", [0f, 0f, 1f]);
            index.Add("orange", [0.9f, 0.2f, 0f]);

            var results = index.Search([1f, 0.1f, 0f], k: 4);

            Assert.HasCount(4, results);

            for (int i = 1; i < results.Count; i++)
            {
                Assert.IsGreaterThanOrEqualTo(results[i - 1].Distance, results[i].Distance);
            }
        }

        [TestMethod]
        public void Search_KLargerThanCount_ReturnsAllItems()
        {
            using var index = CreateIndex();
            index.Add("a", [1f, 0f, 0f]);
            index.Add("b", [0f, 1f, 0f]);

            Assert.HasCount(2, index.Search([1f, 0f, 0f], k: 10));
        }

        [TestMethod]
        public void Search_InvalidArguments_Throws()
        {
            using var index = CreateIndex();
            index.Add("a", [1f, 0f, 0f]);

            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
                index.Search([1f, 0f, 0f], k: 0));

            Assert.ThrowsExactly<ArgumentException>(() =>
                index.Search([1f, 0f], k: 1));

            Assert.ThrowsExactly<ArgumentException>(() =>
                index.Search([1f, float.NaN, 0f], k: 1));
        }

        [TestMethod]
        public void Search_SameSeedAndInput_IsDeterministic()
        {
            var vectors = CreateRandomVectors(count: 200, dimensions: 8, seed: 7);

            using var first = CreateIndex(dimensions: 8);
            using var second = CreateIndex(dimensions: 8);

            for (int i = 0; i < vectors.Count; i++)
            {
                first.Add($"v{i}", vectors[i]);
                second.Add($"v{i}", vectors[i]);
            }

            var query = vectors[0];

            CollectionAssert.AreEqual(
                first.Search(query, k: 10).Select(r => r.NodeId).ToArray(),
                second.Search(query, k: 10).Select(r => r.NodeId).ToArray());
        }

        [TestMethod]
        public void Search_HasHighRecallComparedToBruteForce()
        {
            const int count = 500;
            const int dimensions = 16;
            const int k = 10;

            var vectors = CreateRandomVectors(count, dimensions, seed: 99);
            var metric = new CosineDistance();

            using var index = new HnswIndex<int>(
                dimensions,
                metric,
                new HnswOptions { M = 16, EfConstruction = 200, DefaultEfSearch = 100, RandomSeed = 1 });

            for (int i = 0; i < count; i++)
            {
                index.Add(i, vectors[i]);
            }

            double recallSum = 0;
            const int queryCount = 20;

            for (int q = 0; q < queryCount; q++)
            {
                float[] query = vectors[q * 5];

                var expected = Enumerable.Range(0, count)
                    .OrderBy(i => metric.Distance(query, vectors[i]))
                    .Take(k)
                    .ToHashSet();

                var actual = index.Search(query, k).Select(r => r.Value).ToHashSet();

                recallSum += expected.Intersect(actual).Count() / (double)k;
            }

            Assert.IsGreaterThanOrEqualTo(0.9, recallSum / queryCount);
        }

        [TestMethod]
        public void Search_ConcurrentReadersWhileAdding_DoesNotThrow()
        {
            const int dimensions = 8;
            var vectors = CreateRandomVectors(count: 300, dimensions, seed: 5);

            using var index = CreateIndex(dimensions);
            index.Add("seed", vectors[0]);

            var writer = Task.Run(() =>
            {
                for (int i = 1; i < vectors.Count; i++)
                {
                    index.Add($"v{i}", vectors[i]);
                }
            });

            var readers = Enumerable.Range(0, 4).Select(_ => Task.Run(() =>
            {
                for (int i = 0; i < 200; i++)
                {
                    var found = index.Search(vectors[i % vectors.Count], k: 5);
                    Assert.IsNotNull(found);
                }
            })).ToArray();

            Task.WaitAll([writer, .. readers]);

            Assert.AreEqual(vectors.Count, index.Count);
        }

        [TestMethod]
        public void Dispose_ThenUse_ThrowsObjectDisposedException()
        {
            var index = CreateIndex();
            index.Dispose();

            Assert.ThrowsExactly<ObjectDisposedException>(() =>
                index.Add("a", [1f, 0f, 0f]));

            Assert.ThrowsExactly<ObjectDisposedException>(() =>
                index.Search([1f, 0f, 0f], k: 1));

            // A second Dispose must be harmless.
            index.Dispose();
        }

        private static HnswIndex<string> CreateIndex(int dimensions = 3) =>
            new(
                dimensions,
                new CosineDistance(),
                new HnswOptions
                {
                    M = 16,
                    EfConstruction = 200,
                    DefaultEfSearch = 80,
                    RandomSeed = 12345
                });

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
    }
}
