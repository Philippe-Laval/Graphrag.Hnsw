using GraphRag.Hnsw6.Interfaces;
using GraphRag.Hnsw6.VectorPreprocessors;

namespace GraphRag.Hnsw6.Tests.VectorPreprocessors;

[TestClass]
public sealed class NoOpVectorPreprocessorTest
{
    [TestMethod]
    public void Instance_IsSingleton()
    {
        Assert.AreEqual(NoOpVectorPreprocessor.Instance, NoOpVectorPreprocessor.Instance);
    }

    [TestMethod]
    public void Instance_ImplementsIVectorPreprocessor()
    {
        Assert.IsInstanceOfType<IVectorPreprocessor>(NoOpVectorPreprocessor.Instance);
    }

    [TestMethod]
    public void PersistentId_IsStable()
    {
        Assert.AreEqual("none-v1", NoOpVectorPreprocessor.Instance.PersistentId);
    }

    [TestMethod]
    public void Process_LeavesVectorUnchanged()
    {
        float[] vector = [3f, 4f, -5f, 0f];

        NoOpVectorPreprocessor.Instance.Process(vector);

        CollectionAssert.AreEqual(new[] { 3f, 4f, -5f, 0f }, vector);
    }

    [TestMethod]
    public void Process_ZeroVector_DoesNotThrow()
    {
        float[] vector = [0f, 0f, 0f];

        NoOpVectorPreprocessor.Instance.Process(vector);

        CollectionAssert.AreEqual(new[] { 0f, 0f, 0f }, vector);
    }

    [TestMethod]
    public void Process_EmptyVector_DoesNotThrow()
    {
        NoOpVectorPreprocessor.Instance.Process([]);
    }
}
