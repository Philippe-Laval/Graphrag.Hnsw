namespace GraphRag.Hnsw4.Tests;

[TestClass]
public sealed class VectorNormalizationTest
{
    private const float Tolerance = 1e-5f;

    [TestMethod]
    public void Normalize_KnownVector_ReturnsUnitVector()
    {
        float[] result = VectorNormalization.Normalize([3f, 4f]);

        Assert.AreEqual(0.6f, result[0], Tolerance);
        Assert.AreEqual(0.8f, result[1], Tolerance);
    }

    [TestMethod]
    public void Normalize_DoesNotModifySource()
    {
        float[] source = [3f, 4f];

        _ = VectorNormalization.Normalize(source);

        CollectionAssert.AreEqual(new[] { 3f, 4f }, source);
    }

    [TestMethod]
    public void Normalize_ReturnsNewArrayOfSameLength()
    {
        float[] source = [1f, 2f, 3f];

        float[] result = VectorNormalization.Normalize(source);

        Assert.AreNotSame(source, result);
        Assert.HasCount(source.Length, result);
    }

    [TestMethod]
    public void Normalize_AlreadyNormalizedVector_IsUnchanged()
    {
        float[] result = VectorNormalization.Normalize([0f, 1f, 0f]);

        CollectionAssert.AreEqual(new[] { 0f, 1f, 0f }, result);
    }

    [TestMethod]
    public void Normalize_NegativeValues_KeepSigns()
    {
        float[] result = VectorNormalization.Normalize([-3f, 4f]);

        Assert.AreEqual(-0.6f, result[0], Tolerance);
        Assert.AreEqual(0.8f, result[1], Tolerance);
    }

    [TestMethod]
    [DataRow(1)]
    [DataRow(3)]
    [DataRow(8)]
    [DataRow(17)]
    [DataRow(64)]
    [DataRow(131)]
    public void Normalize_VariousDimensions_ReturnsUnitLengthAndPreservesDirection(int dimensions)
    {
        // Lengths around SIMD widths exercise both the vectorized loop and the scalar tail.
        var random = new Random(1357);
        var source = new float[dimensions];

        for (int i = 0; i < dimensions; i++)
        {
            source[i] = (float)(random.NextDouble() * 2 - 1) + 0.1f;
        }

        float[] result = VectorNormalization.Normalize(source);

        Assert.AreEqual(1.0, Magnitude(result), 1e-4);

        // Direction is preserved: result is a positive scalar multiple of source.
        double scale = Magnitude(source);

        for (int i = 0; i < dimensions; i++)
        {
            Assert.AreEqual(source[i] / scale, result[i], 1e-4);
        }
    }

    [TestMethod]
    public void Normalize_EmptyVector_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = VectorNormalization.Normalize([]);
        });
    }

    [TestMethod]
    public void Normalize_ZeroVector_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = VectorNormalization.Normalize([0f, 0f, 0f]);
        });
    }

    [TestMethod]
    public void Normalize_NonFiniteValues_Throws()
    {
        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = VectorNormalization.Normalize([1f, float.NaN]);
        });

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            _ = VectorNormalization.Normalize([1f, float.PositiveInfinity]);
        });
    }

    [TestMethod]
    public void NormalizeInPlace_KnownVector_ModifiesVector()
    {
        float[] vector = [3f, 4f];

        VectorNormalization.NormalizeInPlace(vector);

        Assert.AreEqual(0.6f, vector[0], Tolerance);
        Assert.AreEqual(0.8f, vector[1], Tolerance);
    }

    [TestMethod]
    public void NormalizeInPlace_MatchesNormalize()
    {
        float[] vector = [1f, -2f, 3f, 4f, -5f, 6f, 7f, 8f, 9f];
        float[] expected = VectorNormalization.Normalize(vector);

        VectorNormalization.NormalizeInPlace(vector);

        CollectionAssert.AreEqual(expected, vector);
    }

    [TestMethod]
    public void NormalizeInPlace_ZeroVector_ThrowsAndLeavesVectorUnchanged()
    {
        float[] vector = [0f, 0f];

        Assert.ThrowsExactly<ArgumentException>(() =>
        {
            VectorNormalization.NormalizeInPlace(vector);
        });

        CollectionAssert.AreEqual(new[] { 0f, 0f }, vector);
    }

    private static double Magnitude(float[] vector)
    {
        double sum = 0;

        foreach (float value in vector)
        {
            sum += (double)value * value;
        }

        return Math.Sqrt(sum);
    }
}
