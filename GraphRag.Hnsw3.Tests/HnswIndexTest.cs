using GraphRag.Hnsw3.Codecs;
using GraphRag.Hnsw3.Distances;

namespace GraphRag.Hnsw3.Tests;

[TestClass]
public sealed class HnswIndexTest
{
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
    public void TestSaveAndLoad()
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

        using var loadedIndex = HnswIndex<string>.Load(
            "vectors.hnsw",
            distanceMetric: new CosineDistance(),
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