using System.Text;

namespace GraphRag.Hnsw3.Tests
{
    [TestClass]
    public sealed class HnswBinaryReaderWriterTest
    {
        private static byte[] Write(Action<HnswBinaryWriter> action, bool checksum = true)
        {
            using var stream = new MemoryStream();

            using (var writer = new HnswBinaryWriter(stream, leaveOpen: true))
            {
                action(writer);

                if (checksum)
                {
                    writer.WriteChecksum();
                }
            }

            return stream.ToArray();
        }

        private static HnswBinaryReader Reader(byte[] data) =>
            new(new MemoryStream(data), leaveOpen: false);

        [TestMethod]
        public void RoundTrip_AllPrimitiveTypes()
        {
            byte[] data = Write(w =>
            {
                w.WriteInt32(-123456);
                w.WriteUInt32(0xDEADBEEF);
                w.WriteUInt64(0x0123456789ABCDEFUL);
                w.WriteSingle(3.14159f);
                w.WriteString("hello");
                w.WriteBytes([1, 2, 3]);
            });

            using var reader = Reader(data);

            Assert.AreEqual(-123456, reader.ReadInt32());
            Assert.AreEqual(0xDEADBEEF, reader.ReadUInt32());
            Assert.AreEqual(0x0123456789ABCDEFUL, reader.ReadUInt64());
            Assert.AreEqual(3.14159f, reader.ReadSingle());
            Assert.AreEqual("hello", reader.ReadString(100));
            CollectionAssert.AreEqual(new byte[] { 1, 2, 3 }, reader.ReadBytes(3));
            reader.ValidateChecksum();
        }

        [TestMethod]
        public void Writer_UsesLittleEndian()
        {
            byte[] data = Write(w =>
            {
                w.WriteInt32(1);
                w.WriteUInt32(0x01020304);
                w.WriteUInt64(0x0102030405060708UL);
            }, checksum: false);

            CollectionAssert.AreEqual(
                new byte[] { 1, 0, 0, 0, 4, 3, 2, 1, 8, 7, 6, 5, 4, 3, 2, 1 },
                data);
        }

        [TestMethod]
        public void WriteSingle_WritesIeeeBitsLittleEndian()
        {
            byte[] data = Write(w => w.WriteSingle(1.0f), checksum: false);

            CollectionAssert.AreEqual(new byte[] { 0x00, 0x00, 0x80, 0x3F }, data);
        }

        [TestMethod]
        public void WriteString_PrefixesUtf8ByteLength()
        {
            byte[] data = Write(w => w.WriteString("é"), checksum: false);

            CollectionAssert.AreEqual(new byte[] { 2, 0, 0, 0, 0xC3, 0xA9 }, data);
        }

        [TestMethod]
        public void WriteString_Null_Throws()
        {
            using var writer = new HnswBinaryWriter(new MemoryStream(), leaveOpen: false);

            Assert.ThrowsExactly<ArgumentNullException>(() => writer.WriteString(null!));
        }

        [TestMethod]
        [DataRow(float.NaN)]
        [DataRow(float.PositiveInfinity)]
        [DataRow(float.NegativeInfinity)]
        [DataRow(0f)]
        [DataRow(float.Epsilon)]
        [DataRow(float.MaxValue)]
        public void Single_SpecialValues_RoundTrip(float value)
        {
            byte[] data = Write(w => w.WriteSingle(value));

            using var reader = Reader(data);

            Assert.AreEqual(value, reader.ReadSingle());
            reader.ValidateChecksum();
        }

        [TestMethod]
        public void Single_NegativeZero_PreservesSignBit()
        {
            byte[] data = Write(w => w.WriteSingle(-0.0f));

            using var reader = Reader(data);

            Assert.IsTrue(float.IsNegative(reader.ReadSingle()));
        }

        [TestMethod]
        [DataRow("")]
        [DataRow("ascii")]
        [DataRow("héllo wörld")]
        [DataRow("日本語")]
        [DataRow("😀 emoji")]
        public void String_RoundTrip(string value)
        {
            byte[] data = Write(w => w.WriteString(value));

            using var reader = Reader(data);

            Assert.AreEqual(value, reader.ReadString(1024));
            reader.ValidateChecksum();
        }

        [TestMethod]
        public void ReadString_LengthAboveMaximum_Throws()
        {
            byte[] data = Write(w => w.WriteString("hello"));

            using var reader = Reader(data);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadString(4));
        }

        [TestMethod]
        public void ReadString_NegativeLength_Throws()
        {
            byte[] data = Write(w => w.WriteInt32(-1));

            using var reader = Reader(data);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadString(100));
        }

        [TestMethod]
        public void ReadString_InvalidUtf8_Throws()
        {
            byte[] data = Write(w =>
            {
                w.WriteInt32(2);
                w.WriteBytes([0xC3, 0x28]);
            });

            using var reader = Reader(data);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadString(100));
        }

        [TestMethod]
        public void Read_TruncatedStream_ThrowsInvalidDataException()
        {
            using var reader = Reader([1, 2]);

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ReadInt32());
        }

        [TestMethod]
        public void ReadBytes_NegativeCount_Throws()
        {
            using var reader = Reader([]);

            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => reader.ReadBytes(-1));
        }

        [TestMethod]
        public void ReadBytes_Zero_ReturnsEmptyArray()
        {
            using var reader = Reader([]);

            Assert.IsEmpty(reader.ReadBytes(0));
        }

        [TestMethod]
        public void Checksum_IsFourBytesAfterPayload()
        {
            byte[] withoutChecksum = Write(w => w.WriteInt32(42), checksum: false);
            byte[] withChecksum = Write(w => w.WriteInt32(42));

            Assert.HasCount(withoutChecksum.Length + 4, withChecksum);
            CollectionAssert.AreEqual(withoutChecksum, withChecksum[..withoutChecksum.Length]);
        }

        [TestMethod]
        public void ValidateChecksum_CorruptedPayload_Throws()
        {
            byte[] data = Write(w => w.WriteInt32(42));
            data[0] ^= 0xFF;

            using var reader = Reader(data);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_CorruptedChecksum_Throws()
        {
            byte[] data = Write(w => w.WriteInt32(42));
            data[^1] ^= 0xFF;

            using var reader = Reader(data);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_Missing_Throws()
        {
            byte[] data = Write(w => w.WriteInt32(42), checksum: false);

            using var reader = Reader(data);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_TrailingData_Throws()
        {
            byte[] data = [.. Write(w => w.WriteInt32(42)), 0x00];

            using var reader = Reader(data);
            reader.ReadInt32();

            Assert.ThrowsExactly<InvalidDataException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void ValidateChecksum_Twice_Throws()
        {
            byte[] data = Write(w => w.WriteInt32(42));

            using var reader = Reader(data);
            reader.ReadInt32();
            reader.ValidateChecksum();

            Assert.ThrowsExactly<InvalidOperationException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void Read_AfterChecksumValidation_Throws()
        {
            byte[] data = Write(w => w.WriteInt32(42));

            using var reader = Reader(data);
            reader.ReadInt32();
            reader.ValidateChecksum();

            Assert.ThrowsExactly<InvalidOperationException>(() => reader.ReadInt32());
        }

        [TestMethod]
        public void Writer_WriteAfterChecksum_Throws()
        {
            using var writer = new HnswBinaryWriter(new MemoryStream(), leaveOpen: false);
            writer.WriteChecksum();

            Assert.ThrowsExactly<InvalidOperationException>(() => writer.WriteInt32(1));
        }

        [TestMethod]
        public void Writer_ChecksumTwice_Throws()
        {
            using var writer = new HnswBinaryWriter(new MemoryStream(), leaveOpen: false);
            writer.WriteChecksum();

            Assert.ThrowsExactly<InvalidOperationException>(() => writer.WriteChecksum());
        }

        [TestMethod]
        public void Writer_Disposed_Throws()
        {
            var writer = new HnswBinaryWriter(new MemoryStream(), leaveOpen: false);
            writer.Dispose();

            Assert.ThrowsExactly<ObjectDisposedException>(() => writer.WriteInt32(1));
            Assert.ThrowsExactly<ObjectDisposedException>(() => writer.WriteChecksum());
            Assert.ThrowsExactly<ObjectDisposedException>(() => writer.Flush());
        }

        [TestMethod]
        public void Reader_Disposed_Throws()
        {
            var reader = Reader([0, 0, 0, 0]);
            reader.Dispose();

            Assert.ThrowsExactly<ObjectDisposedException>(() => reader.ReadInt32());
            Assert.ThrowsExactly<ObjectDisposedException>(() => reader.ValidateChecksum());
        }

        [TestMethod]
        public void Dispose_IsIdempotent()
        {
            var writer = new HnswBinaryWriter(new MemoryStream(), leaveOpen: false);
            writer.Dispose();
            writer.Dispose();

            var reader = Reader([]);
            reader.Dispose();
            reader.Dispose();
        }

        [TestMethod]
        public void LeaveOpen_ControlsStreamLifetime()
        {
            var kept = new MemoryStream();
            new HnswBinaryWriter(kept, leaveOpen: true).Dispose();
            Assert.IsTrue(kept.CanWrite);

            var closed = new MemoryStream();
            new HnswBinaryWriter(closed, leaveOpen: false).Dispose();
            Assert.IsFalse(closed.CanWrite);

            var readKept = new MemoryStream();
            new HnswBinaryReader(readKept, leaveOpen: true).Dispose();
            Assert.IsTrue(readKept.CanRead);

            var readClosed = new MemoryStream();
            new HnswBinaryReader(readClosed, leaveOpen: false).Dispose();
            Assert.IsFalse(readClosed.CanRead);
        }

        [TestMethod]
        public void Flush_FlushesUnderlyingStream()
        {
            using var stream = new FlushTrackingStream();
            using var writer = new HnswBinaryWriter(stream, leaveOpen: true);

            writer.Flush();

            Assert.IsTrue(stream.Flushed);
        }

        [TestMethod]
        public void Checksum_DependsOnAllWrittenData()
        {
            byte[] a = Write(w => w.WriteString("abc"));
            byte[] b = Write(w => w.WriteString("abd"));

            CollectionAssert.AreNotEqual(a[^4..], b[^4..]);
        }

        [TestMethod]
        public void LargePayload_RoundTrip()
        {
            string text = new('x', 100_000);
            byte[] data = Write(w =>
            {
                w.WriteString(text);
                w.WriteBytes(Encoding.UTF8.GetBytes("tail"));
            });

            using var reader = Reader(data);

            Assert.AreEqual(text, reader.ReadString(200_000));
            CollectionAssert.AreEqual(Encoding.UTF8.GetBytes("tail"), reader.ReadBytes(4));
            reader.ValidateChecksum();
        }

        private sealed class FlushTrackingStream : MemoryStream
        {
            public bool Flushed { get; private set; }

            public override void Flush()
            {
                Flushed = true;
                base.Flush();
            }
        }
    }
}
