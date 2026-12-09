using System;
using System.Collections.Generic;
using System.Text;
using GraphRag.Hnsw2.Interfaces;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;

namespace GraphRag.Hnsw2.Codecs;

/// <summary>
/// JSON-serializable values
/// </summary>
/// <typeparam name="T"></typeparam>
public sealed class JsonValueCodec<T> : IHnswValueCodec<T>
{
    // The JsonTypeInfo for the type T, used for serialization and deserialization.
    // Using source-generated JsonTypeInfo<T> avoids reflection-heavy serialization.
    private readonly JsonTypeInfo<T> _typeInfo;

    public JsonValueCodec(JsonTypeInfo<T> typeInfo)
    {
        ArgumentNullException.ThrowIfNull(typeInfo);
        _typeInfo = typeInfo;
    }

    public byte[] Encode(T value)
    {
        return JsonSerializer.SerializeToUtf8Bytes(value, _typeInfo);
    }

    public T Decode(ReadOnlySpan<byte> data)
    {
        return JsonSerializer.Deserialize(data, _typeInfo)
            ?? throw new InvalidDataException(
                "The persisted value deserialized to null.");
    }
}
