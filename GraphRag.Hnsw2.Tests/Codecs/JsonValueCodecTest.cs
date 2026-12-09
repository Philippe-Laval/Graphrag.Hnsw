using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using GraphRag.Hnsw2.Codecs;
using GraphRag.Hnsw2.Interfaces;

namespace GraphRag.Hnsw2.Tests.Codecs;

[TestClass]
public sealed class JsonValueCodecTest
{
    private readonly JsonValueCodec<CodecTestDocument> _codec =
        new(CodecTestJsonContext.Default.CodecTestDocument);

    [TestMethod]
    public void ImplementsIHnswValueCodec()
    {
        Assert.IsInstanceOfType<IHnswValueCodec<CodecTestDocument>>(_codec);
    }

    [TestMethod]
    public void Constructor_NullTypeInfo_Throws()
    {
        Assert.ThrowsExactly<ArgumentNullException>(() =>
        {
            _ = new JsonValueCodec<CodecTestDocument>(null!);
        });
    }

    [TestMethod]
    public void Encode_ProducesExpectedJson()
    {
        var document = new CodecTestDocument { DbId = 1, Name = "Red" };

        string json = Encoding.UTF8.GetString(_codec.Encode(document));

        Assert.AreEqual("{\"dbId\":1,\"name\":\"Red\"}", json);
    }

    [TestMethod]
    public void EncodeThenDecode_RoundTrips()
    {
        var document = new CodecTestDocument
        {
            DbId = 42,
            Name = "Orange – « couleur » 😀"
        };

        CodecTestDocument decoded = _codec.Decode(_codec.Encode(document));

        Assert.AreEqual(document.DbId, decoded.DbId);
        Assert.AreEqual(document.Name, decoded.Name);
    }

    [TestMethod]
    public void Decode_ValidJson_ReturnsValue()
    {
        byte[] data = Encoding.UTF8.GetBytes("{\"dbId\":7,\"name\":\"Green\"}");

        CodecTestDocument decoded = _codec.Decode(data);

        Assert.AreEqual(7, decoded.DbId);
        Assert.AreEqual("Green", decoded.Name);
    }

    [TestMethod]
    public void Decode_JsonNull_ThrowsInvalidDataException()
    {
        byte[] data = Encoding.UTF8.GetBytes("null");

        Assert.ThrowsExactly<InvalidDataException>(() =>
        {
            _ = _codec.Decode(data);
        });
    }

    [TestMethod]
    public void Decode_MalformedJson_ThrowsJsonException()
    {
        byte[] data = Encoding.UTF8.GetBytes("{ not json");

        Assert.ThrowsExactly<JsonException>(() =>
        {
            _ = _codec.Decode(data);
        });
    }

    [TestMethod]
    public void Decode_EmptyData_ThrowsJsonException()
    {
        Assert.ThrowsExactly<JsonException>(() =>
        {
            _ = _codec.Decode([]);
        });
    }
}

public sealed class CodecTestDocument
{
    public int DbId { get; set; }

    public string Name { get; set; } = string.Empty;
}

[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    WriteIndented = false)]
[JsonSerializable(typeof(CodecTestDocument))]
internal partial class CodecTestJsonContext : JsonSerializerContext
{
}
