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

            foreach (var result in results)
            {
                Console.WriteLine(
                    $"{result.Value}: distance={result.Distance:F4}");
            }
        }
    }
}
