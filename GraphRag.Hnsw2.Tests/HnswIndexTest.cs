using GraphRag.Hnsw2.Codecs;
using GraphRag.Hnsw2.Distances;

namespace GraphRag.Hnsw2.Tests
{
    [TestClass]
    public sealed class HnswIndexTest
    {
        [TestMethod]
        public void TestSaveAndLoad_Utf8StringValueCodec()
        {
            var codec = new Utf8StringValueCodec();

            var options = new HnswOptions
            {
                M = 16,
                EfConstruction = 200,
                DefaultEfSearch = 80,
                RandomSeed = 12345
            };

            using (var index = new HnswIndex<string>(
                       dimensions: 3,
                       distanceMetric: new CosineDistance(),
                       options))
            {
                index.Add("red", [1.0f, 0.0f, 0.0f]);
                index.Add("green", [0.0f, 1.0f, 0.0f]);
                index.Add("orange", [0.9f, 0.2f, 0.0f]);

                index.Save("vectors.hnsw", codec);
            }

            using var loadedIndex = HnswIndex<string>.Load(
                "vectors.hnsw",
                distanceMetric: new CosineDistance(),
                valueCodec: codec);

            var results = loadedIndex.Search(
                query: [1.0f, 0.1f, 0.0f],
                k: 2);

            foreach (var result in results)
            {
                Console.WriteLine(
                    $"{result.Value}: {result.Distance:F4}");
            }
        }

        [TestMethod]
        public void TestSaveAndLoad_JsonValueCodec()
        {
            var codec = new JsonValueCodec<MyValue>(ApplicationJsonContext.Default.MyValue);

            var options = new HnswOptions
            {
                M = 16,
                EfConstruction = 200,
                DefaultEfSearch = 80,
                RandomSeed = 12345
            };

            using (var index = new HnswIndex<MyValue>(
                       dimensions: 3,
                       distanceMetric: new CosineDistance(),
                       options))
            {
                MyValue value1 = new MyValue
                {
                    DbId = 1,
                    Name = "Red",
                    Description = "The color red"
                };

                MyValue value2 = new MyValue
                {
                    DbId = 2,
                    Name = "Green",
                    Description = "The color green"
                };

                MyValue value3 = new MyValue
                {
                    DbId = 3,
                    Name = "Orange",
                    Description = "The color orange"
                };

                index.Add(value1, [1.0f, 0.0f, 0.0f]);
                index.Add(value2, [0.0f, 1.0f, 0.0f]);
                index.Add(value3, [0.9f, 0.2f, 0.0f]);

                index.Save("vectors2.hnsw", codec);
            }

            using var loadedIndex = HnswIndex<MyValue>.Load(
                "vectors2.hnsw",
                distanceMetric: new CosineDistance(),
                valueCodec: codec);

            var results = loadedIndex.Search(
                query: [1.0f, 0.1f, 0.0f],
                k: 2);

            foreach (var result in results)
            {
                Console.WriteLine(
                    $"{result.Value}: {result.Distance:F4}");
            }
        }

    }
}
