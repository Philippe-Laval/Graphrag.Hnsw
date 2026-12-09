using System.Text;
using GraphRag.Hnsw4.Codecs;
using GraphRag.Hnsw4.Interfaces;

namespace GraphRag.Hnsw4.Tests.Codecs;

[TestClass]
public sealed class Utf8StringValueCodecTest
{
    private readonly Utf8StringValueCodec _codec = new();

    [TestMethod]
    public void ImplementsIHnswValueCodec()
    {
        Assert.IsInstanceOfType<IHnswValueCodec<string>>(_codec);
    }

    [TestMethod]
    public void Encode_AsciiString_ReturnsUtf8Bytes()
    {
        byte[] bytes = _codec.Encode("abc");

        CollectionAssert.AreEqual(Encoding.UTF8.GetBytes("abc"), bytes);
    }

    [TestMethod]
    public void Encode_EmptyString_ReturnsEmptyArray()
    {
        Assert.IsEmpty(_codec.Encode(string.Empty));
    }

    [TestMethod]
    public void Encode_Null_Throws()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() =>
        {
            _ = _codec.Encode(null!);
        });
    }

    [TestMethod]
    public void Decode_EmptySpan_ReturnsEmptyString()
    {
        Assert.AreEqual(string.Empty, _codec.Decode([]));
    }

    [TestMethod]
    [DataRow("")]
    [DataRow("hello")]
    [DataRow("héllo wörld")]
    [DataRow("日本語のテキスト")]
    [DataRow("emoji 😀 test")]
    [DataRow("line1\nline2\r\n\ttabbed")]
    public void EncodeThenDecode_RoundTrips(string value)
    {
        byte[] bytes = _codec.Encode(value);

        Assert.AreEqual(value, _codec.Decode(bytes));
    }

    [TestMethod]
    public void Encode_MultiByteCharacters_UsesMoreBytesThanChars()
    {
        byte[] bytes = _codec.Encode("é");

        Assert.HasCount(2, bytes);
    }
}
