using System.Text.Json.Serialization;

namespace GraphRag.Hnsw6.Tests;

[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    WriteIndented = false)]
[JsonSerializable(typeof(MyDocument))]
internal partial class ApplicationJsonContext : JsonSerializerContext
{
}

// The compiler generates ApplicationJsonContext.Default.MyDocument,
// which is the JsonTypeInfo<MyDocument> required by the codec.
