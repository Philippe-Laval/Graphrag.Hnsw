using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw2.Interfaces;

/// <summary>
/// This avoids coupling the index to JSON, protobuf, MessagePack, or any particular serializer.
/// </summary>
/// <typeparam name="T"></typeparam>
public interface IHnswValueCodec<T>
{
    byte[] Encode(T value);

    T Decode(ReadOnlySpan<byte> data);
}