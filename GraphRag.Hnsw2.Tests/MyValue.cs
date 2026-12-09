using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw2.Tests
{
    public class MyValue
    {
        public int DbId { get; set; }
        public string Name { get; set; } = string.Empty;
        public string Description { get; set; } = string.Empty;

        public override string ToString()
        {
            return $"{DbId}: {Name} - {Description}";
        }
    }
}
