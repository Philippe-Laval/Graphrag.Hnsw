using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json.Serialization;

namespace GraphRag.Hnsw6.Tests;

// JSON schema compatibility
//
// Your HNSW format has its own version number, but the JSON representation of MyDocument also forms part of the persisted contract.
//
// Adding an optional property is generally straightforward
// because the deserializer will simply ignore missing values.
// However, removing or renaming properties can break deserialization or lose data.
//
// public sealed record MyDocument(
//      string DocumentId,
//      string Title,
//      string? Category = null);
//
// Renaming or removing properties can lose data or break deserialization.
// For persisted values, use explicit JSON property names so C# refactoring does not accidentally change the storage schema:


// Using System.Text.Json.Serialization.JsonPropertyName to specify the property names in the JSON representation
public sealed record MyDocument(
    // With explicit names, renaming DocumentId in C# does not automatically alter the persisted "documentId" field.
    [property: JsonPropertyName("documentId")]
            string DocumentId,

    [property: JsonPropertyName("title")]
            string Title,

    [property: JsonPropertyName("category")]
            string? Category = null);


//public sealed record MyDocument(
//    string DocumentId,
//    string Title);