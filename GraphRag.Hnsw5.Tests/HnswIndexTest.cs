using GraphRag.Hnsw5.Codecs;
using GraphRag.Hnsw5.Distances;
using GraphRag.Hnsw5.VectorPreprocessors;

namespace GraphRag.Hnsw5.Tests
{
    [TestClass]
    public sealed class HnswIndexTest
    {
        [TestMethod]
        public void TestSquaredEuclideanDistance()
        {
            var options = new HnswOptions
            {
                M = 16,
                EfConstruction = 200,
                DefaultEfSearch = 80,
                RandomSeed = 12345
            };

            // When using SquaredEuclideanDistanceWithVector, the vectors do not need to be preprocessed to have unit length.
            using var index = new HnswIndex<string>(
                                    dimensions: 3,
                                    distanceMetric: new SquaredEuclideanDistanceWithVector(),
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

        [TestMethod]
        public void TestNormalizedCosineDistance()
        {
            var options = new HnswOptions
            {
                M = 16,
                EfConstruction = 200,
                DefaultEfSearch = 80,
                RandomSeed = 12345
            };

            // When using NormalizedCosineDistanceWithVector, the vectors must be preprocessed to have unit length.
            using var index = new HnswIndex<string>(
                                    dimensions: 3,
                                    distanceMetric: new NormalizedCosineDistanceWithVector(),
                                    options,
                                    vectorPreprocessor: UnitLengthVectorPreprocessor.Instance);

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

        [TestMethod]
        public void TestCosineDistanceWithVector()
        {
            var options = new HnswOptions
            {
                M = 16,
                EfConstruction = 200,
                DefaultEfSearch = 80,
                RandomSeed = 12345
            };

            // When using CosineDistanceWithVector, the vectors do not need to be preprocessed to have unit length.
            using var index = new HnswIndex<string>(
                                    dimensions: 3,
                                    distanceMetric: new CosineDistanceWithVector(),
                                    options,
                                    vectorPreprocessor: null);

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
        


        [TestMethod]
        public void TestRebuild()
        {
            using var index = new HnswIndex<string>(
                                    dimensions: 3,
                                    distanceMetric: new CosineDistance());

            int redId = index.Add(
                "red",
                [1.0f, 0.0f, 0.0f]);

            int orangeId = index.Add(
                "orange",
                [0.9f, 0.2f, 0.0f]);

            int greenId = index.Add(
                "green",
                [0.0f, 1.0f, 0.0f]);

            index.Delete(orangeId);

            // Searches can traverse orange, but cannot return it.
            var results = index.Search(
                [1.0f, 0.1f, 0.0f],
                k: 2);

            Console.WriteLine(index.Count);        // 3
            Console.WriteLine(index.ActiveCount);  // 2
            Console.WriteLine(index.DeletedCount); // 1

            HnswRebuildResult<string> rebuild =
                index.Rebuild();

            using HnswIndex<string> compacted =
                rebuild.Index;

            Console.WriteLine(compacted.Count);        // 2
            Console.WriteLine(compacted.DeletedCount); // 0

            int newRedId = rebuild.NodeIdMap[redId];
            int newGreenId = rebuild.NodeIdMap[greenId];

            // orangeId is absent from NodeIdMap.
        }

        [TestMethod]
        public void TestSaveAndLoad_version3()
        {
            var metric = new NormalizedCosineDistanceWithVector();
            var preprocessor = UnitLengthVectorPreprocessor.Instance;
            var codec = new Utf8StringValueCodec();

            using var index = new HnswIndex<string>(
                dimensions: 768,
                distanceMetric: metric,
                options: new HnswOptions(),
                vectorPreprocessor: preprocessor);

            index.Save("vectors.hnsw", codec);

            using HnswIndex<string> loaded =
                HnswIndex<string>.Load(
                    "vectors.hnsw",
                    metric,
                    preprocessor,
                    codec);
        }

        [TestMethod]
        public void TestSaveAndLoad_version1_or_2()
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
                int redId = index.Add("red", [1.0f, 0.0f, 0.0f]);
                int greenId = index.Add("green", [0.0f, 1.0f, 0.0f]);
                int orangeId = index.Add("orange", [0.9f, 0.2f, 0.0f]);

                index.Delete(orangeId);

                index.Save("vectors.hnsw", codec);
            }

            // For older version 1 or 2 indexes, load with the no-op preprocessor
            using var loadedIndex = HnswIndex<string>.Load(
                "vectors.hnsw",
                distanceMetric: new CosineDistance(),
                vectorPreprocessor: NoOpVectorPreprocessor.Instance,
                valueCodec: codec);

            Console.WriteLine(loadedIndex.Count);        // 3
            Console.WriteLine(loadedIndex.ActiveCount);  // 2
            Console.WriteLine(loadedIndex.DeletedCount); // 1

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
