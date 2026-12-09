using GraphRag.Hnsw2.Codecs;
using GraphRag.Hnsw2.Distances;

namespace GraphRag.Hnsw2.Tests
{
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

        [TestMethod]
        public void TestSaveAndLoad_Utf8StringValueCodec()
        {
            var codec = new Utf8StringValueCodec();
            string path = NewTempPath();

            try
            {
                using (var index = CreateStringIndex())
                {
                    index.Save(path, codec);
                }

                using var loadedIndex = HnswIndex<string>.Load(
                    path,
                    distanceMetric: new CosineDistance(),
                    valueCodec: codec);

                Assert.AreEqual(3, loadedIndex.Count);
                Assert.AreEqual(3, loadedIndex.Dimensions);

                var results = loadedIndex.Search(query: [1.0f, 0.1f, 0.0f], k: 2);

                Assert.HasCount(2, results);
                Assert.AreEqual("red", results[0].Value);
                Assert.AreEqual("orange", results[1].Value);
                Assert.IsLessThanOrEqualTo(results[1].Distance, results[0].Distance);
            }
            finally
            {
                File.Delete(path);
            }
        }

        [TestMethod]
        public void TestSaveAndLoad_JsonValueCodec()
        {
            var codec = new JsonValueCodec<MyValue>(ApplicationJsonContext.Default.MyValue);
            string path = NewTempPath();

            try
            {
                using (var index = new HnswIndex<MyValue>(3, new CosineDistance(), Options))
                {
                    index.Add(new MyValue { DbId = 1, Name = "Red", Description = "The color red" }, [1.0f, 0.0f, 0.0f]);
                    index.Add(new MyValue { DbId = 2, Name = "Green", Description = "The color green" }, [0.0f, 1.0f, 0.0f]);
                    index.Add(new MyValue { DbId = 3, Name = "Orange", Description = "The color orange" }, [0.9f, 0.2f, 0.0f]);

                    index.Save(path, codec);
                }

                using var loadedIndex = HnswIndex<MyValue>.Load(
                    path,
                    distanceMetric: new CosineDistance(),
                    valueCodec: codec);

                var results = loadedIndex.Search(query: [1.0f, 0.1f, 0.0f], k: 2);

                Assert.HasCount(2, results);
                Assert.AreEqual(1, results[0].Value.DbId);
                Assert.AreEqual("Red", results[0].Value.Name);
                Assert.AreEqual("The color red", results[0].Value.Description);
                Assert.AreEqual(3, results[1].Value.DbId);
                Assert.AreEqual("Orange", results[1].Value.Name);
            }
            finally
            {
                File.Delete(path);
            }
        }

        [TestMethod]
        public void SaveAndLoad_Stream_PreservesValuesVectorsAndSearchResults()
        {
            var codec = new Utf8StringValueCodec();
            var vectors = CreateRandomVectors(count: 200, dimensions: 8, seed: 3);

            using var original = new HnswIndex<string>(8, new CosineDistance(), Options);

            for (int i = 0; i < vectors.Count; i++)
            {
                original.Add($"v{i}", vectors[i]);
            }

            using var stream = new MemoryStream();
            original.Save(stream, codec, leaveOpen: true);
            stream.Position = 0;

            using var loaded = HnswIndex<string>.Load(stream, new CosineDistance(), codec);

            Assert.AreEqual(original.Count, loaded.Count);
            Assert.AreEqual(original.Dimensions, loaded.Dimensions);

            for (int id = 0; id < original.Count; id++)
            {
                Assert.IsTrue(loaded.TryGetValue(id, out string? value));
                Assert.AreEqual($"v{id}", value);

                Assert.IsTrue(loaded.TryGetVector(id, out float[]? vector));
                CollectionAssert.AreEqual(vectors[id], vector);
            }

            for (int q = 0; q < 10; q++)
            {
                CollectionAssert.AreEqual(
                    original.Search(vectors[q], k: 5).Select(r => r.NodeId).ToArray(),
                    loaded.Search(vectors[q], k: 5).Select(r => r.NodeId).ToArray());
            }
        }

        [TestMethod]
        public void SaveAndLoad_EmptyIndex_RoundTrips()
        {
            var codec = new Utf8StringValueCodec();

            using var original = new HnswIndex<string>(3, new CosineDistance(), Options);
            using var stream = new MemoryStream();
            original.Save(stream, codec, leaveOpen: true);
            stream.Position = 0;

            using var loaded = HnswIndex<string>.Load(stream, new CosineDistance(), codec);

            Assert.AreEqual(0, loaded.Count);
            Assert.IsEmpty(loaded.Search([1f, 0f, 0f], k: 3));
        }

        [TestMethod]
        public void Load_IndexCanBeExtendedAfterLoading()
        {
            var codec = new Utf8StringValueCodec();
            using var stream = new MemoryStream();

            using (var original = CreateStringIndex())
            {
                original.Save(stream, codec, leaveOpen: true);
            }

            stream.Position = 0;
            using var loaded = HnswIndex<string>.Load(stream, new CosineDistance(), codec);

            int id = loaded.Add("blue", [0f, 0f, 1f]);

            Assert.AreEqual(3, id);
            Assert.AreEqual(4, loaded.Count);
            Assert.AreEqual("blue", loaded.Search([0f, 0f, 1f], k: 1)[0].Value);
        }

        [TestMethod]
        public void Save_Stream_LeaveOpenControlsStreamLifetime()
        {
            var codec = new Utf8StringValueCodec();
            using var index = CreateStringIndex();

            using var kept = new MemoryStream();
            index.Save(kept, codec, leaveOpen: true);
            Assert.IsTrue(kept.CanWrite);
            Assert.IsGreaterThan(0, kept.Length);

            var closed = new MemoryStream();
            index.Save(closed, codec, leaveOpen: false);
            Assert.IsFalse(closed.CanWrite);
        }

        [TestMethod]
        public void Save_InvalidArguments_Throws()
        {
            var codec = new Utf8StringValueCodec();
            using var index = CreateStringIndex();

            Assert.ThrowsExactly<ArgumentNullException>(() => index.Save((Stream)null!, codec));
            Assert.ThrowsExactly<ArgumentNullException>(() => index.Save(new MemoryStream(), null!));
            Assert.ThrowsExactly<ArgumentException>(() => index.Save(string.Empty, codec));

            using var readOnly = new MemoryStream([], writable: false);
            Assert.ThrowsExactly<ArgumentException>(() => index.Save(readOnly, codec));
        }

        [TestMethod]
        public void Load_InvalidArguments_Throws()
        {
            var codec = new Utf8StringValueCodec();

            Assert.ThrowsExactly<ArgumentNullException>(() =>
                HnswIndex<string>.Load((Stream)null!, new CosineDistance(), codec));

            Assert.ThrowsExactly<ArgumentNullException>(() =>
                HnswIndex<string>.Load(new MemoryStream(), null!, codec));

            Assert.ThrowsExactly<ArgumentNullException>(() =>
                HnswIndex<string>.Load(new MemoryStream(), new CosineDistance(), null!));
        }

        [TestMethod]
        public void Load_InvalidMagic_ThrowsInvalidDataException()
        {
            using var stream = new MemoryStream(Enumerable.Repeat((byte)0xFF, 64).ToArray());

            Assert.ThrowsExactly<InvalidDataException>(() =>
                HnswIndex<string>.Load(stream, new CosineDistance(), new Utf8StringValueCodec()));
        }

        [TestMethod]
        public void Save_AfterDispose_ThrowsObjectDisposedException()
        {
            var index = CreateStringIndex();
            index.Dispose();

            Assert.ThrowsExactly<ObjectDisposedException>(() =>
                index.Save(new MemoryStream(), new Utf8StringValueCodec()));
        }

        [TestMethod]
        public void Save_ToPath_CreatesMissingDirectory()
        {
            string directory = Path.Combine(Path.GetTempPath(), "hnsw-" + Guid.NewGuid().ToString("N"));
            string path = Path.Combine(directory, "nested", "index.hnsw");

            try
            {
                using var index = CreateStringIndex();
                index.Save(path, new Utf8StringValueCodec());

                Assert.IsTrue(File.Exists(path));
            }
            finally
            {
                if (Directory.Exists(directory))
                {
                    Directory.Delete(directory, recursive: true);
                }
            }
        }

        private static HnswIndex<string> CreateStringIndex()
        {
            var index = new HnswIndex<string>(3, new CosineDistance(), Options);

            index.Add("red", [1.0f, 0.0f, 0.0f]);
            index.Add("green", [0.0f, 1.0f, 0.0f]);
            index.Add("orange", [0.9f, 0.2f, 0.0f]);

            return index;
        }

        // Unique path per test so tests can run in parallel without file collisions.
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
    }
}
