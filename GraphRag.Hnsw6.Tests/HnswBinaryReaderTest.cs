using System.Buffers.Binary;
using System.Text;

namespace GraphRag.Hnsw6.Tests
{
    /// <summary>
    /// Tests <see cref="HnswBinaryReader"/> in isolation: input bytes are built by hand
    /// so the reader does not depend on <see cref="HnswBinaryWriter"/>.
    /// </summary>
    [TestClass]
    public sealed class HnswBinaryReaderTest
    {
        private static HnswBinaryReader CreateReader(byte[] data, bool leaveOpen = false) =>
            new(new MemoryStream(data), leaveOpen);

        // Appends the CRC-32 of the payload, computed independently of the writer.
        private static byte[] WithChecksum(params byte[] payload)
        {
            uint crc = Crc32.Finalize(Crc32.Update(Crc32.InitialValue, payload));
            var result = new byte[payload.Length + sizeof(uint)];
            payload.CopyTo(result, 0);
            BinaryPrimitives.WriteUInt32LittleEndian(result.AsSpan(payload.Length), crc);
            return result;
        }

        [TestMethod]
        public void ReadInt32_ReadsLittleEndian()
        {
            using var reader = CreateReader([0x78, 0x56, 0x34, 0x12]);

            Assert.AreEqual(0x12345678, reader.ReadInt32());
        }

        [TestMethod]
        public void ReadInt32_NegativeValue()
        {
            using var reader = CreateReader([0xFF, 0xFF, 0xFF, 0xFF]);

            Assert.AreEqual(-1, reader.ReadInt32());
        }

        [TestMethod]
        public void ReadUInt32_ReadsLittleEndian()
        {
            using var reader = CreateReader([0xEF, 0xBE, 0xAD, 0xDE]);

            Assert.AreEqual(0xDEADBEEF, reader.ReadUInt32());
        }

        [TestMethod]
        public void ReadUInt64_ReadsLittleEndian()
        {
            using var reader = CreateReader([0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]);

            Assert.AreEqual(0x0102030405060708UL, reader.ReadUInt64());
        }

        [TestMethod]
        public void ReadSingle_ReadsIeeeBits()
        {
            using var reader = CreateReader([0x00, 0x00, 0x80, 0x3F]);

            Assert.AreEqual(1.0f, reader.ReadSingle());
        }

        [TestMethod]
        public void ReadSingle_NaN()
        {
            using var reader = CreateReader([0x00, 0x00, 0xC0, 0x7F]);

            Assert.IsTrue(float.IsNaN(reader.ReadSingle()));
        }

        [TestMethod]
        public void ReadString_Ascii()
        {
            using var reader = CreateReader([3, 0, 0, 0, (byte)'a', (byte)'b', (byte)'c']);

            Assert.AreEqual("abc", reader.ReadString(10));
        }

        [TestMethod]
        public void ReadString_MultiByteUtf8()
        {
            using var reader = CreateReader([2, 0, 0, 0, 0xC3, 0xA9]);

            Assert.AreEqual("é", reader.ReadString(10));
        }

        [TestMethod]
        public void ReadString_ZeroLength_ReturnsEmpty()
        {
            using var reader = CreateReader([0, 0, 0, 0]);

            Assert.AreEqual(string.Empty, reader.ReadString(10));
        }

        [TestMethod]
        public void ReadString_LengthEqualToMaximum_IsAccepted()
        {
            using var reader = CreateReader([2, 0, 0, 0, (byte)'o', (byte)'k']);

            Assert.AreEqual("ok", reader.ReadString(2));
        }

        [TestMethod]
        public void ReadString_LengthAboveMaximum_Throws()
        {
            using var reader = CreateReader([3, 0, 0, 0, (byte)'a', (byte)'b', (byte)'c']);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadString(2));
        }

        [TestMethod]
        public void ReadString_NegativeLength_Throws()
        {
            using var reader = CreateReader([0xFF, 0xFF, 0xFF, 0xFF]);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadString(10));
        }

        [TestMethod]
        public void ReadString_InvalidUtf8_Throws()
        {
            using var reader = CreateReader([2, 0, 0, 0, 0xC3, 0x28]);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadString(10));
        }

        [TestMethod]
        public void ReadString_DeclaredLengthExceedsStream_Throws()
        {
            using var reader = CreateReader([10, 0, 0, 0, (byte)'a']);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadString(100));
        }

        [TestMethod]
        public void ReadBytes_ReturnsRequestedBytes()
        {
            using var reader = CreateReader([1, 2, 3, 4, 5]);

            CollectionAssert.AreEqual(new byte[] { 1, 2, 3 }, reader.ReadBytes(3));
            CollectionAssert.AreEqual(new byte[] { 4, 5 }, reader.ReadBytes(2));
        }

        [TestMethod]
        public void ReadBytes_Zero_ReturnsEmptyArray()
        {
            using var reader = CreateReader([]);

            Assert.IsEmpty(reader.ReadBytes(0));
        }

        [TestMethod]
        public void ReadBytes_NegativeCount_Throws()
        {
            using var reader = CreateReader([1]);

            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => reader.ReadBytes(-1));
        }

        [TestMethod]
        public void ReadBytes_NotEnoughData_ThrowsInvalidDataException()
        {
            using var reader = CreateReader([1, 2]);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadBytes(3));
        }

        [TestMethod]
        public void ReadInt32_PartialData_ThrowsInvalidDataException()
        {
            using var reader = CreateReader([1, 2, 3]);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadInt32());
        }

        [TestMethod]
        public void ReadUInt64_EmptyStream_ThrowsInvalidDataException()
        {
            using var reader = CreateReader([]);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadUInt64());
        }

        [TestMethod]
        public void ValidateChecksum_ValidPayload_Succeeds()
        {
            using var reader = CreateReader(WithChecksum(1, 0, 0, 0, 9, 9));

            Assert.AreEqual(1, reader.ReadInt32());
            CollectionAssert.AreEqual(new byte[] { 9, 9 }, reader.ReadBytes(2));
            reader.ValidateChecksum();
        }

        [TestMethod]
        public void ValidateChecksum_EmptyPayload_Succeeds()
        {
            using var reader = CreateReader(WithChecksum());

            reader.ValidateChecksum();
        }

        [TestMethod]
        public void ValidateChecksum_WrongChecksum_Throws()
        {
            byte[] data = WithChecksum(1, 0, 0, 0);
            data[^1] ^= 0x01;

            using var reader = CreateReader(data);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_PayloadModified_Throws()
        {
            byte[] data = WithChecksum(1, 0, 0, 0);
            data[0] = 2;

            using var reader = CreateReader(data);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_PayloadNotFullyRead_Throws()
        {
            using var reader = CreateReader(WithChecksum(1, 0, 0, 0, 5, 6, 7, 8));

            reader.ReadInt32();

            // The unread payload bytes are not part of the running CRC.
            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_MissingChecksum_Throws()
        {
            using var reader = CreateReader([1, 0, 0, 0]);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_TruncatedChecksum_Throws()
        {
            byte[] data = WithChecksum(1, 0, 0, 0)[..^2];

            using var reader = CreateReader(data);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_TrailingBytes_Throws()
        {
            byte[] data = [.. WithChecksum(1, 0, 0, 0), 0xAB];

            using var reader = CreateReader(data);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_CalledTwice_Throws()
        {
            using var reader = CreateReader(WithChecksum(1, 0, 0, 0));
            reader.ReadInt32();
            reader.ValidateChecksum();

            Assert.ThrowsExactly<InvalidOperationException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void Read_AfterValidateChecksum_Throws()
        {
            using var reader = CreateReader(WithChecksum(1, 0, 0, 0));
            reader.ReadInt32();
            reader.ValidateChecksum();

            Assert.ThrowsExactly<InvalidOperationException>(() => reader.ReadInt32());
            Assert.ThrowsExactly<InvalidOperationException>(() => reader.ReadBytes(1));
        }

        [TestMethod]
        public void Reader_AfterDispose_ThrowsObjectDisposedException()
        {
            var reader = CreateReader(WithChecksum(1, 0, 0, 0));
            reader.Dispose();

            Assert.ThrowsExactly<ObjectDisposedException>(() => reader.ReadInt32());
            Assert.ThrowsExactly<ObjectDisposedException>(() => reader.ReadBytes(1));
            Assert.ThrowsExactly<ObjectDisposedException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void Dispose_CalledTwice_DoesNotThrow()
        {
            var reader = CreateReader([]);

            reader.Dispose();
            reader.Dispose();
        }

        [TestMethod]
        public void Dispose_LeaveOpenFalse_ClosesStream()
        {
            var stream = new MemoryStream([1, 2, 3, 4]);

            new HnswBinaryReader(stream, leaveOpen: false).Dispose();

            Assert.IsFalse(stream.CanRead);
        }

        [TestMethod]
        public void Dispose_LeaveOpenTrue_KeepsStreamOpen()
        {
            var stream = new MemoryStream([1, 2, 3, 4]);

            new HnswBinaryReader(stream, leaveOpen: true).Dispose();

            Assert.IsTrue(stream.CanRead);
        }

        [TestMethod]
        public void Read_ConsumesStreamSequentially()
        {
            byte[] payload =
            [
                1, 0, 0, 0,
                2, 0, 0, 0, 0, 0, 0, 0,
                2, 0, 0, 0, (byte)'h', (byte)'i'
            ];

            using var reader = CreateReader(WithChecksum(payload));

            Assert.AreEqual(1u, reader.ReadUInt32());
            Assert.AreEqual(2UL, reader.ReadUInt64());
            Assert.AreEqual("hi", reader.ReadString(10));
            reader.ValidateChecksum();
        }

        [TestMethod]
        public void ReadString_LargeString_WithMatchingChecksum()
        {
            string text = new('é', 5_000);
            byte[] utf8 = Encoding.UTF8.GetBytes(text);
            byte[] length = BitConverter.GetBytes(utf8.Length);

            using var reader = CreateReader(WithChecksum([.. length, .. utf8]));

            Assert.AreEqual(text, reader.ReadString(utf8.Length));
            reader.ValidateChecksum();
        }
    }
}
