using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw2;

/// <summary>
/// CRC32 implementation based on the polynomial 0xEDB88320.
/// </summary>
internal static class Crc32
{
    public const uint InitialValue = 0xFFFF_FFFF;

    private const uint Polynomial = 0xEDB8_8320;

    private static readonly uint[] Table = CreateTable();

    public static uint Update(uint current, ReadOnlySpan<byte> data)
    {
        uint crc = current;

        for (int i = 0; i < data.Length; i++)
        {
            int tableIndex = (byte)(crc ^ data[i]);
            crc = Table[tableIndex] ^ (crc >> 8);
        }

        return crc;
    }

    public static uint Finalize(uint current)
    {
        return current ^ 0xFFFF_FFFF;
    }

    private static uint[] CreateTable()
    {
        var table = new uint[256];

        for (uint index = 0;
             index < table.Length;
             index++)
        {
            uint value = index;

            for (int bit = 0; bit < 8; bit++)
            {
                value = (value & 1) != 0
                    ? Polynomial ^ (value >> 1)
                    : value >> 1;
            }

            table[index] = value;
        }

        return table;
    }
}
