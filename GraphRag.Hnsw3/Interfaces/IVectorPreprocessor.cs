using System;
using System.Collections.Generic;
using System.Text;

namespace GraphRag.Hnsw3.Interfaces;

public interface IVectorPreprocessor
{
    void Process(Span<float> vector);
}

