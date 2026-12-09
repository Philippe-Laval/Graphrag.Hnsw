using System;
using System.Collections.Generic;
using System.Text;

// <summary>
// One important consequence is that **node IDs change during rebuilding**.
// External systems should either apply `NodeIdMap` after each rebuild or
// use stable application identifiers stored in `T` rather than treating
// the internal HNSW node ID as a permanent document ID.
// </summary>

namespace GraphRag.Hnsw2.Tests
{
    public class MyValue
    {
        /// <summary>
        /// Stable application identifiers
        /// </summary>
        public int DbId { get; set; }
        public string Name { get; set; } = string.Empty;
        public string Description { get; set; } = string.Empty;

        public override string ToString()
        {
            return $"{DbId}: {Name} - {Description}";
        }
    }
}
