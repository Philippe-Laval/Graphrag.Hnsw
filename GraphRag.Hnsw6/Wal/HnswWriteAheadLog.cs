using System.Buffers;
using System.Buffers.Binary;

namespace GraphRag.Hnsw6.Wal;

/// <summary>
/// Append-only, segmented write-ahead log for HNSW mutations.
///
/// Segment file: "wal-{baseLsn:D20}.log".
///
/// Header (28 bytes, little-endian):
///   8 bytes  Magic "HNSWWAL\0"
///   UInt32   Format version (1)
///   UInt32   Feature flags
///   UInt64   Base LSN (LSN of the first record of the segment)
///   UInt32   CRC-32 of the preceding 24 bytes
///
/// Record:
///   UInt32   Payload length
///   UInt64   LSN
///   Byte     Operation (see <see cref="WalOperation"/>)
///   Int32    Node ID
///   Byte[]   Payload (Add only: Int32 value length, value bytes, Int32 dimensions, Single[] vector)
///   UInt32   CRC-32 of every preceding byte of the record
///
/// Every batch is followed by a Commit record. The type is not thread-safe: callers
/// must serialize access (CrashSafeHnswStore does it through its writer gate).
/// </summary>
internal sealed class HnswWriteAheadLog : IDisposable
{
    private const int HeaderBytes = 28;
    private const int FixedRecordBytes = 17;
    private const int CrcBytes = 4;
    private const uint FormatVersion = 1;
    private const string SegmentPrefix = "wal-";
    private const string SegmentExtension = ".log";

    private static ReadOnlySpan<byte> Magic => "HNSWWAL\0"u8;

    private readonly WalOptions _options;
    private readonly HnswLoadLimits _limits;
    private readonly string _directory;
    private readonly List<string> _livePaths;

    private FileStream _stream;
    private string _currentPath;
    /// <summary>
    /// Gets or sets the log sequence number for the next entry.
    /// </summary>
    private ulong _nextLsn;
    private bool _currentHasRecords;
    private long _lastFlushTicks;
    private bool _disposed;

    /// <summary>
    /// Initializes a write-ahead log with its storage, configuration, and recovery state.
    /// </summary>
    /// <param name="directory">The directory containing the write-ahead log files.</param>
    /// <param name="options">The options controlling write-ahead log behavior.</param>
    /// <param name="limits">The limits applied when loading the write-ahead log.</param>
    /// <param name="livePaths">The paths to write-ahead log files that remain live.</param>
    /// <param name="stream">The file stream for the current write-ahead log file.</param>
    /// <param name="currentPath">The path to the current write-ahead log file.</param>
    /// <param name="nextLsn">The log sequence number assigned to the next record.</param>
    /// <param name="currentHasRecords">Whether the current write-ahead log file contains records.</param>
    /// <param name="recordsSinceCheckpoint">The number of records written since the most recent checkpoint.</param>
    private HnswWriteAheadLog(
        string directory,
        WalOptions options,
        HnswLoadLimits limits,
        List<string> livePaths,
        FileStream stream,
        string currentPath,
        ulong nextLsn,
        bool currentHasRecords,
        int recordsSinceCheckpoint)
    {
        _directory = directory;
        _options = options;
        _limits = limits;
        _livePaths = livePaths;
        _stream = stream;
        _currentPath = currentPath;
        _nextLsn = nextLsn;
        _currentHasRecords = currentHasRecords;
        RecordsSinceCheckpoint = recordsSinceCheckpoint;
        _lastFlushTicks = Environment.TickCount64;
    }

    /// <summary>
    /// Number of data records (commit markers excluded) logged since the last checkpoint.
    /// </summary>
    public int RecordsSinceCheckpoint { get; private set; }

    public ulong NextLsn => _nextLsn;

    /// <summary>
    /// Opens the log, repairs a torn tail and returns the committed records in order.
    /// </summary>
    /// <param name="directory">The directory containing the write-ahead log files.</param>
    /// <param name="options">The options controlling write-ahead log behavior.</param>
    /// <param name="limits">The limits applied when loading the write-ahead log.</param>
    /// <param name="committedRecords">The list to populate with committed records.</param>
    /// <returns>The opened write-ahead log.</returns>
    /// <exception cref="InvalidDataException"></exception>
    public static HnswWriteAheadLog Open(
        string directory,
        WalOptions options,
        HnswLoadLimits limits,
        out List<WalRecord> committedRecords)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(limits);

        options.Validate();
        limits.Validate();

        Directory.CreateDirectory(directory);

        string[] paths = Directory.GetFiles(directory, SegmentPrefix + "*" + SegmentExtension);
        Array.Sort(paths, StringComparer.Ordinal);

        int maxPayload = GetMaximumPayload(limits);

        var committed = new List<WalRecord>();
        var livePaths = new List<string>();

        ulong nextLsn = 1;
        bool haveExpectedLsn = false;
        int lastCommittedEnd = HeaderBytes;

        for (int i = 0; i < paths.Length; i++)
        {
            string path = paths[i];
            bool isLast = i == paths.Length - 1;
            byte[] data = File.ReadAllBytes(path);

            if (!TryReadHeader(data, out ulong baseLsn))
            {
                // A crash while creating the newest segment can leave a short or zero-filled file.
                if (isLast && (data.Length < HeaderBytes || !data.AsSpan().ContainsAnyExcept((byte)0)))
                {
                    File.Delete(path);
                    continue;
                }

                throw new InvalidDataException(
                    $"The write-ahead log segment '{path}' has an invalid header.");
            }

            if (haveExpectedLsn && baseLsn != nextLsn)
            {
                throw new InvalidDataException(
                    $"The write-ahead log segment '{path}' starts at LSN {baseLsn} but LSN {nextLsn} was expected.");
            }

            haveExpectedLsn = true;
            nextLsn = baseLsn;

            List<ScannedRecord> scanned = ScanSegment(
                path,
                data,
                baseLsn,
                isLast,
                maxPayload,
                limits);

            var pending = new List<WalRecord>();
            int committedEnd = HeaderBytes;

            foreach (ScannedRecord entry in scanned)
            {
                if (entry.Record.Operation == WalOperation.Commit)
                {
                    committed.AddRange(pending);
                    pending.Clear();
                    committedEnd = entry.End;
                    nextLsn = entry.Lsn + 1;
                }
                else
                {
                    pending.Add(entry.Record);
                }
            }

            if (pending.Count > 0 && !isLast)
            {
                throw new InvalidDataException(
                    $"The write-ahead log segment '{path}' ends with an uncommitted batch but is not the last segment.");
            }

            livePaths.Add(path);
            lastCommittedEnd = committedEnd;
        }

        FileStream stream;
        string currentPath;
        bool currentHasRecords;

        if (livePaths.Count == 0)
        {
            currentPath = GetSegmentPath(directory, nextLsn);
            stream = CreateSegment(currentPath, nextLsn);
            livePaths.Add(currentPath);
            currentHasRecords = false;
        }
        else
        {
            currentPath = livePaths[^1];

            stream = new FileStream(
                currentPath,
                FileMode.Open,
                FileAccess.Write,
                FileShare.Read,
                bufferSize: 0);

            // Drops a torn tail and any uncommitted batch.
            stream.SetLength(lastCommittedEnd);
            stream.Seek(0, SeekOrigin.End);
            stream.Flush(flushToDisk: true);

            currentHasRecords = lastCommittedEnd > HeaderBytes;
        }

        committedRecords = committed;

        return new HnswWriteAheadLog(
            directory,
            options,
            limits,
            livePaths,
            stream,
            currentPath,
            nextLsn,
            currentHasRecords,
            committed.Count);
    }

    /// <summary>
    /// Appends one atomic batch (the records followed by a commit marker).
    /// </summary>
    /// <param name="records">The records to append as a single atomic batch.</param>
    public void Append(IReadOnlyList<WalRecord> records)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(records);

        if (records.Count == 0)
        {
            return;
        }

        int maxPayload = GetMaximumPayload(_limits);

        // Validate the records before writing to avoid leaving a torn batch in the log.
        foreach (WalRecord record in records)
        {
            if (record.Operation == WalOperation.Commit || record.PayloadLength > maxPayload)
            {
                throw new InvalidOperationException(
                    "A write-ahead log record is invalid or exceeds the configured limits.");
            }
        }

        // Rotate the segment if it has records and is at or above the maximum size.
        if (_currentHasRecords && _stream.Length >= _options.MaximumSegmentBytes)
        {
            Rotate();
        }

        var buffer = new ArrayBufferWriter<byte>();
        ulong lsn = _nextLsn;

        foreach (WalRecord record in records)
        {
            WriteRecord(buffer, lsn++, record);
        }

        WriteRecord(buffer, lsn++, WalRecord.Commit());

        long previousLength = _stream.Length;

        try
        {
            _stream.Write(buffer.WrittenSpan);
            FlushAccordingToPolicy();
        }
        catch
        {
            try
            {
                _stream.SetLength(previousLength);
                _stream.Seek(0, SeekOrigin.End);
            }
            catch
            {
                // The original exception is more useful than a failed cleanup.
            }

            throw;
        }

        _nextLsn = lsn;
        _currentHasRecords = true;
        RecordsSinceCheckpoint += records.Count;
    }

    /// <summary>
    /// Discards every segment once a snapshot covering the whole log is durable.
    /// </summary>
    public void Checkpoint()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_currentHasRecords)
        {
            Rotate();
        }

        // Delete oldest first so a failure leaves a contiguous suffix of segments.
        // Leftover segments are harmless: replay skips records already in the snapshot.
        for (int i = 0; i < _livePaths.Count - 1;)
        {
            try
            {
                File.Delete(_livePaths[i]);
            }
            catch (IOException)
            {
                break;
            }
            catch (UnauthorizedAccessException)
            {
                break;
            }

            _livePaths.RemoveAt(i);
        }

        RecordsSinceCheckpoint = 0;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        try
        {
            _stream.Flush(flushToDisk: true);
        }
        finally
        {
            _stream.Dispose();
        }
    }

    /// <summary>
    /// Closes the current segment and creates a new segment starting at the next log sequence number.
    /// </summary>
    private void Rotate()
    {
        _stream.Flush(flushToDisk: true);
        _stream.Dispose();

        _currentPath = GetSegmentPath(_directory, _nextLsn);
        _stream = CreateSegment(_currentPath, _nextLsn);
        _livePaths.Add(_currentPath);
        _currentHasRecords = false;
    }

    /// <summary>
    /// Flushes the write-ahead log stream according to the configured durability policy.
    /// </summary>
    /// <remarks>Uses a disk flush immediately in always-durability mode 
    /// or after the configured flush interval.</remarks>
    private void FlushAccordingToPolicy()
    {
        if (_options.DurabilityMode == WalDurabilityMode.Always)
        {
            _stream.Flush(flushToDisk: true);
            return;
        }

        long now = Environment.TickCount64;

        if (now - _lastFlushTicks >= (long)_options.FlushInterval.TotalMilliseconds)
        {
            _stream.Flush(flushToDisk: true);
            _lastFlushTicks = now;
        }
    }

    private static int GetMaximumPayload(HnswLoadLimits limits) =>
        checked((2 * sizeof(int)) + limits.MaximumValueBytes + (limits.MaximumDimensions * sizeof(float)));

    private static string GetSegmentPath(string directory, ulong baseLsn) =>
        Path.Combine(directory, $"{SegmentPrefix}{baseLsn:D20}{SegmentExtension}");

    private static FileStream CreateSegment(string path, ulong baseLsn)
    {
        var stream = new FileStream(
            path,
            FileMode.CreateNew,
            FileAccess.Write,
            FileShare.Read,
            bufferSize: 0);

        try
        {
            Span<byte> header = stackalloc byte[HeaderBytes];
            Magic.CopyTo(header);
            BinaryPrimitives.WriteUInt32LittleEndian(header[8..], FormatVersion);
            BinaryPrimitives.WriteUInt32LittleEndian(header[12..], 0);
            BinaryPrimitives.WriteUInt64LittleEndian(header[16..], baseLsn);
            BinaryPrimitives.WriteUInt32LittleEndian(header[24..], ComputeCrc(header[..24]));

            stream.Write(header);
            stream.Flush(flushToDisk: true);

            return stream;
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    private static bool TryReadHeader(ReadOnlySpan<byte> data, out ulong baseLsn)
    {
        baseLsn = 0;

        if (data.Length < HeaderBytes
            || !data[..8].SequenceEqual(Magic)
            || BinaryPrimitives.ReadUInt32LittleEndian(data[24..]) != ComputeCrc(data[..24]))
        {
            return false;
        }

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(data[8..]);

        if (version != FormatVersion)
        {
            throw new InvalidDataException(
                $"Unsupported write-ahead log format version {version}.");
        }

        baseLsn = BinaryPrimitives.ReadUInt64LittleEndian(data[16..]);
        return true;
    }

    private static uint ComputeCrc(ReadOnlySpan<byte> data) =>
        Crc32.Finalize(Crc32.Update(Crc32.InitialValue, data));

    private static void WriteRecord(
        ArrayBufferWriter<byte> buffer,
        ulong lsn,
        WalRecord record)
    {
        int payloadLength = record.PayloadLength;
        int total = FixedRecordBytes + payloadLength + CrcBytes;
        Span<byte> span = buffer.GetSpan(total)[..total];

        BinaryPrimitives.WriteUInt32LittleEndian(span, (uint)payloadLength);
        BinaryPrimitives.WriteUInt64LittleEndian(span[4..], lsn);
        span[12] = (byte)record.Operation;
        BinaryPrimitives.WriteInt32LittleEndian(span[13..], record.NodeId);

        if (record.Operation == WalOperation.Add)
        {
            Span<byte> payload = span.Slice(FixedRecordBytes, payloadLength);

            BinaryPrimitives.WriteInt32LittleEndian(payload, record.EncodedValue.Length);
            record.EncodedValue.CopyTo(payload[sizeof(int)..]);

            int offset = sizeof(int) + record.EncodedValue.Length;
            BinaryPrimitives.WriteInt32LittleEndian(payload[offset..], record.Vector.Length);
            offset += sizeof(int);

            foreach (float component in record.Vector)
            {
                BinaryPrimitives.WriteSingleLittleEndian(payload[offset..], component);
                offset += sizeof(float);
            }
        }

        int crcOffset = FixedRecordBytes + payloadLength;
        BinaryPrimitives.WriteUInt32LittleEndian(span[crcOffset..], ComputeCrc(span[..crcOffset]));

        buffer.Advance(total);
    }

    /// <summary>
    /// Scans a WAL segment and validates and decodes its records.
    /// </summary>
    /// <remarks>Torn record headers or tails are tolerated only when the segment is incomplete.</remarks>
    /// <param name="path">The path of the WAL file.</param>
    /// <param name="data">The bytes in the WAL segment.</param>
    /// <param name="expectedLsn">The log sequence number expected for the first record.</param>
    /// <param name="isLast">Whether the segment is the final segment in the WAL.</param>
    /// <param name="maxPayload">The maximum permitted payload length, in bytes.</param>
    /// <param name="limits">The limits applied when decoding WAL records.</param>
    /// <returns>The validated records decoded from the segment.</returns>
    private static List<ScannedRecord> ScanSegment(
        string path,
        byte[] data,
        ulong expectedLsn,
        bool isLast,
        int maxPayload,
        HnswLoadLimits limits)
    {
        var records = new List<ScannedRecord>();
        int position = HeaderBytes;

        while (position < data.Length)
        {
            ReadOnlySpan<byte> rest = data.AsSpan(position);

            if (rest.Length < FixedRecordBytes + CrcBytes)
            {
                ThrowUnlessTornTail(path, position, isLast, "incomplete record header");
                break;
            }

            uint payloadLength = BinaryPrimitives.ReadUInt32LittleEndian(rest);

            if (payloadLength > (uint)maxPayload)
            {
                // A zero-filled tail is a normal artifact of a crash on some file systems.
                if (!rest.ContainsAnyExcept((byte)0))
                {
                    ThrowUnlessTornTail(path, position, isLast, "zero-filled tail");
                    break;
                }

                throw Corrupt(path, position, "record length exceeds the configured limits");
            }

            int total = FixedRecordBytes + (int)payloadLength + CrcBytes;

            if (total > rest.Length)
            {
                ThrowUnlessTornTail(path, position, isLast, "incomplete record");
                break;
            }

            int crcOffset = total - CrcBytes;

            if (BinaryPrimitives.ReadUInt32LittleEndian(rest[crcOffset..]) != ComputeCrc(rest[..crcOffset]))
            {
                // A bad record that is the last data in the file is a torn write.
                // A bad record followed by more data is genuine corruption.
                if (total == rest.Length || !rest.ContainsAnyExcept((byte)0))
                {
                    ThrowUnlessTornTail(path, position, isLast, "checksum mismatch at the tail");
                    break;
                }

                throw Corrupt(path, position, "checksum mismatch");
            }

            ulong lsn = BinaryPrimitives.ReadUInt64LittleEndian(rest[4..]);
            byte operationByte = rest[12];
            int nodeId = BinaryPrimitives.ReadInt32LittleEndian(rest[13..]);

            if (operationByte is < (byte)WalOperation.Add or > (byte)WalOperation.Commit)
            {
                throw Corrupt(path, position, $"unknown operation {operationByte}");
            }

            if (lsn != expectedLsn)
            {
                throw Corrupt(path, position, $"LSN {lsn} found, {expectedLsn} expected");
            }

            WalRecord record = DecodeRecord(
                path,
                position,
                (WalOperation)operationByte,
                nodeId,
                rest.Slice(FixedRecordBytes, (int)payloadLength),
                limits);

            position += total;
            expectedLsn++;
            records.Add(new ScannedRecord(record, lsn, position));
        }

        return records;
    }

    /// <summary>
    /// Decodes a write-ahead log record and validates its payload.
    /// </summary>
    /// <remarks>Throws an exception when the operation is unknown or the payload is malformed.</remarks>
    /// <param name="path">The path of the write-ahead log file.</param>
    /// <param name="position">The record position within the write-ahead log file.</param>
    /// <param name="operation">The operation represented by the record.</param>
    /// <param name="nodeId">The identifier of the node associated with the record.</param>
    /// <param name="payload">The encoded record payload.</param>
    /// <param name="limits">The limits used to validate payload values and vector dimensions.</param>
    /// <returns>The decoded write-ahead log record.</returns>
    private static WalRecord DecodeRecord(
        string path,
        int position,
        WalOperation operation,
        int nodeId,
        ReadOnlySpan<byte> payload,
        HnswLoadLimits limits)
    {
        switch (operation)
        {
            case WalOperation.Add:
            {
                if (payload.Length < 2 * sizeof(int))
                {
                    throw Corrupt(path, position, "Add payload is too short");
                }

                int valueLength = BinaryPrimitives.ReadInt32LittleEndian(payload);

                if (valueLength < 0
                    || valueLength > limits.MaximumValueBytes
                    || payload.Length < (2 * sizeof(int)) + valueLength)
                {
                    throw Corrupt(path, position, "invalid value length");
                }

                int dimensions = BinaryPrimitives.ReadInt32LittleEndian(payload[(sizeof(int) + valueLength)..]);

                if (dimensions < 0
                    || dimensions > limits.MaximumDimensions
                    || payload.Length != (2 * sizeof(int)) + valueLength + ((long)dimensions * sizeof(float)))
                {
                    throw Corrupt(path, position, "invalid vector length");
                }

                byte[] value = payload.Slice(sizeof(int), valueLength).ToArray();
                var vector = new float[dimensions];
                int offset = (2 * sizeof(int)) + valueLength;

                for (int i = 0; i < vector.Length; i++)
                {
                    vector[i] = BinaryPrimitives.ReadSingleLittleEndian(payload[offset..]);
                    offset += sizeof(float);
                }

                return WalRecord.Add(nodeId, value, vector);
            }

            case WalOperation.Delete:
            case WalOperation.Restore:
            case WalOperation.Commit:
                if (payload.Length != 0)
                {
                    throw Corrupt(path, position, "unexpected payload");
                }

                return operation switch
                {
                    WalOperation.Delete => WalRecord.Delete(nodeId),
                    WalOperation.Restore => WalRecord.Restore(nodeId),
                    _ => WalRecord.Commit()
                };

            default:
                throw Corrupt(path, position, "unknown operation");
        }
    }

    private static void ThrowUnlessTornTail(string path, int position, bool isLast, string reason)
    {
        if (!isLast)
        {
            throw Corrupt(path, position, reason + " in a segment that is not the last one");
        }
    }

    private static InvalidDataException Corrupt(string path, int position, string reason) =>
        new($"The write-ahead log segment '{path}' is corrupt at offset {position}: {reason}.");

    private readonly record struct ScannedRecord(WalRecord Record, ulong Lsn, int End);
}
