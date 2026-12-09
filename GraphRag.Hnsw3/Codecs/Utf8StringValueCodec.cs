using GraphRag.Hnsw3.Interfaces;
using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw3.Codecs;

/// <summary>
/// A UTF-8 string codec
/// </summary>
public sealed class Utf8StringValueCodec : IHnswValueCodec<string>
{
    public byte[] Encode(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return Encoding.UTF8.GetBytes(value);
    }

    public string Decode(ReadOnlySpan<byte> data)
    {
        return Encoding.UTF8.GetString(data);
    }
}
