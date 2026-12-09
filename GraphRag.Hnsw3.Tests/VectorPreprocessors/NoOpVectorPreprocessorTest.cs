using GraphRag.Hnsw3.Interfaces;
using GraphRag.Hnsw3.VectorPreprocessors;

namespace GraphRag.Hnsw3.Tests.VectorPreprocessors;

[TestClass]
public sealed class NoOpVectorPreprocessorTest
{
    [TestMethod]
    public void Instance_IsSingleton()
    {
        Assert.AreSame(NoOpVectorPreprocessor.Instance, NoOpVectorPreprocessor.Instance);
    }

    [TestMethod]
    public void Instance_ImplementsIVectorPreprocessor()
    {
        Assert.IsInstanceOfType<IVectorPreprocessor>(NoOpVectorPreprocessor.Instance);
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
