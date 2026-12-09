using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Runtime.Intrinsics.Arm;
using System.Text;

namespace GraphRag.Hnsw5;

internal sealed class HnswBinaryWriter : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private uint _crc = Crc32.InitialValue;
    private bool _checksumWritten;
    private bool _disposed;

    public HnswBinaryWriter(
        Stream stream,
        bool leaveOpen)
    {
        _stream = stream;
        _leaveOpen = leaveOpen;
    }

    public void WriteBoolean(bool value)
    {
        Span<byte> buffer = stackalloc byte[1];
        buffer[0] = value ? (byte)1 : (byte)0;
        WriteBytes(buffer);
    }

    public void WriteInt32(int value)
    {
        Span<byte> buffer = stackalloc byte[sizeof(int)];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, value);
        WriteBytes(buffer);
    }

    public void WriteUInt32(uint value)
    {
        Span<byte> buffer = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(buffer, value);
        WriteBytes(buffer);
    }

    public void WriteUInt64(ulong value)
    {
        Span<byte> buffer = stackalloc byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(buffer, value);
        WriteBytes(buffer);
    }

    public void WriteSingle(float value)
    {
        WriteInt32(BitConverter.SingleToInt32Bits(value));
    }

    public void WriteString(string value)
    {
        ArgumentNullException.ThrowIfNull(value);

        int byteCount = Encoding.UTF8.GetByteCount(value);
        WriteInt32(byteCount);

        if (byteCount == 0)
        {
            return;
        }

        byte[] buffer = Encoding.UTF8.GetBytes(value);
        WriteBytes(buffer);
    }

    public void WriteBytes(ReadOnlySpan<byte> data)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_checksumWritten)
        {
            throw new InvalidOperationException(
                "No data may be written after the checksum.");
        }

        _stream.Write(data);
        _crc = Crc32.Update(_crc, data);
    }

    public void WriteChecksum()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_checksumWritten)
        {
            throw new InvalidOperationException(
                "The checksum has already been written.");
        }

        uint checksum = Crc32.Finalize(_crc);

        Span<byte> buffer = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(
            buffer,
            checksum);

        // The checksum does not include itself.
        _stream.Write(buffer);
        _checksumWritten = true;
    }

    public void Flush()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _stream.Flush();
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        if (!_leaveOpen)
        {
            _stream.Dispose();
        }

        _disposed = true;
    }
}