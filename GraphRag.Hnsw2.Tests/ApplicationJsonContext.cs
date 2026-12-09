using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json.Serialization;

namespace GraphRag.Hnsw2.Tests
{
    [JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    WriteIndented = false)]
    [JsonSerializable(typeof(MyValue))]
    internal partial class ApplicationJsonContext : JsonSerializerContext
    {
    }
}

// The compiler generates ApplicationJsonContext.Default.MyValue,
// which is the JsonTypeInfo<MyValue> required by the codec.