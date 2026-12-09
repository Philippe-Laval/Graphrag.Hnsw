using System.Buffers.Binary;
using System.Runtime.Intrinsics.Arm;
using System.Text;

namespace GraphRag.Hnsw6;

internal sealed class HnswBinaryReader : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private uint _crc = Crc32.InitialValue;
    private bool _checksumValidated;
    private bool _disposed;

    public HnswBinaryReader(
        Stream stream,
        bool leaveOpen)
    {
        _stream = stream;
        _leaveOpen = leaveOpen;
    }

    public bool ReadBoolean()
    {
        Span<byte> buffer = stackalloc byte[1];
        ReadExactlyAndHash(buffer);

        return buffer[0] switch
        {
            0 => false,
            1 => true,
            _ => throw new InvalidDataException(
                $"Invalid Boolean value: {buffer[0]}.")
        };
    }

    public int ReadInt32()
    {
        Span<byte> buffer = stackalloc byte[sizeof(int)];
        ReadExactlyAndHash(buffer);

        return BinaryPrimitives.ReadInt32LittleEndian(buffer);
    }

    public uint ReadUInt32()
    {
        Span<byte> buffer = stackalloc byte[sizeof(uint)];
        ReadExactlyAndHash(buffer);

        return BinaryPrimitives.ReadUInt32LittleEndian(buffer);
    }

    public ulong ReadUInt64()
    {
        Span<byte> buffer = stackalloc byte[sizeof(ulong)];
        ReadExactlyAndHash(buffer);

        return BinaryPrimitives.ReadUInt64LittleEndian(buffer);
    }

    public float ReadSingle()
    {
        return BitConverter.Int32BitsToSingle(ReadInt32());
    }

    public string ReadString(int maximumByteLength)
    {
        int length = ReadInt32();

        if (length < 0 ||
            length > maximumByteLength)
        {
            throw new InvalidDataException(
                $"Invalid UTF-8 string length: {length}.");
        }

        if (length == 0)
        {
            return string.Empty;
        }

        byte[] bytes = ReadBytes(length);

        try
        {
            return new UTF8Encoding(
                encoderShouldEmitUTF8Identifier: false,
                throwOnInvalidBytes: true)
                .GetString(bytes);
        }
        catch (DecoderFallbackException exception)
        {
            throw new InvalidDataException(
                "The persisted string is not valid UTF-8.",
                exception);
        }
    }

    public byte[] ReadBytes(int count)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (count < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }

        var data = new byte[count];
        ReadExactlyAndHash(data);
        return data;
    }

    public void ValidateChecksum()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_checksumValidated)
        {
            throw new InvalidOperationException(
                "The checksum has already been validated.");
        }

        Span<byte> checksumBuffer = stackalloc byte[sizeof(uint)];

        try
        {
            _stream.ReadExactly(checksumBuffer);
        }
        catch (EndOfStreamException exception)
        {
            throw new InvalidDataException(
                "The persisted index does not contain a checksum.",
                exception);
        }

        uint expected = BinaryPrimitives.ReadUInt32LittleEndian(
            checksumBuffer);

        uint actual = Crc32.Finalize(_crc);

        if (expected != actual)
        {
            throw new InvalidDataException(
                $"The HNSW index checksum is invalid. " +
                $"Expected 0x{expected:X8}, calculated 0x{actual:X8}.");
        }

        // Reject appended bytes. This catches accidental concatenation and
        // ensures the complete stream conforms to this format.
        if (_stream.ReadByte() != -1)
        {
            throw new InvalidDataException(
                "Unexpected data was found after the HNSW checksum.");
        }

        _checksumValidated = true;
    }

    private void ReadExactlyAndHash(Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_checksumValidated)
        {
            throw new InvalidOperationException(
                "No data may be read after checksum validation.");
        }

        try
        {
            _stream.ReadExactly(destination);
        }
        catch (EndOfStreamException exception)
        {
            throw new InvalidDataException(
                "The persisted HNSW index ended unexpectedly.",
                exception);
        }

        _crc = Crc32.Update(_crc, destination);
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
