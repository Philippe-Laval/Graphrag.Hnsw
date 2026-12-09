using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests.VectorPreprocessors;

[TestClass]
public sealed class UnitLengthVectorPreprocessorTest
{
    private const float Tolerance = 1e-5f;

    [TestMethod]
    public void Instance_IsSingleton()
    {
        Assert.AreEqual(UnitLengthVectorPreprocessor.Instance, UnitLengthVectorPreprocessor.Instance);
    }

    [TestMethod]
    public void Instance_ImplementsIVectorPreprocessor()
    {
        Assert.IsInstanceOfType<IVectorPreprocessor>(UnitLengthVectorPreprocessor.Instance);
    }

    [TestMethod]
    public void PersistentId_IsStable()
    {
        Assert.AreEqual("unit-length-v1", UnitLengthVectorPreprocessor.Instance.PersistentId);
    }

    [TestMethod]
    public void PersistentId_DiffersFromNoOpPreprocessor()
    {
        Assert.AreNotEqual(
            NoOpVectorPreprocessor.Instance.PersistentId,
            UnitLengthVectorPreprocessor.Instance.PersistentId);
    }

    [TestMethod]
    public void Process_KnownVector_NormalizesInPlace()
    {
        float[] vector = [3f, 4f];

        UnitLengthVectorPreprocessor.Instance.Process(vector);

        Assert.AreEqual(0.6f, vector[0], Tolerance);
        Assert.AreEqual(0.8f, vector[1], Tolerance);
    }

    [TestMethod]
    [DataRow(1)]
    [DataRow(3)]
    [DataRow(8)]
    [DataRow(17)]
    [DataRow(131)]
    public void Process_VariousDimensions_ProducesUnitLength(int dimensions)
    {
        var random = new Random(8642);
        var vector = new float[dimensions];

        for (int i = 0; i < dimensions; i++)
        {
            vector[i] = (float)(random.NextDouble() * 2 - 1) + 0.1f;
        }

        UnitLengthVectorPreprocessor.Instance.Process(vector);

        double sum = 0;

        foreach (float value in vector)
        {
            sum += (double)value * value;
        }

        Assert.AreEqual(1.0, Math.Sqrt(sum), 1e-4);
    }

    [TestMethod]
    public void Process_MatchesVectorNormalization()
    {
        float[] source = [1f, -2f, 3f, 4f, -5f];
        float[] expected = VectorNormalization.Normalize(source);
        float[] vector = [.. source];

        UnitLengthVectorPreprocessor.Instance.Process(vector);

        CollectionAssert.AreEqual(expected, vector);
    }

    [TestMethod]
    public void Process_IsIdempotent()
    {
        float[] vector = [1f, 2f, 3f];

        UnitLengthVectorPreprocessor.Instance.Process(vector);
        float[] once = [.. vector];
        UnitLengthVectorPreprocessor.Instance.Process(vector);

        for (int i = 0; i < vector.Length; i++)
        {
            Assert.AreEqual(once[i], vector[i], Tolerance);
        }
    }

    [TestMethod]
    public void Process_ZeroVector_Throws()
    {
        float[] vector = [0f, 0f];

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            UnitLengthVectorPreprocessor.Instance.Process(vector);
        });
    }

    [TestMethod]
    public void Process_EmptyVector_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            UnitLengthVectorPreprocessor.Instance.Process([]);
        });
    }
}
