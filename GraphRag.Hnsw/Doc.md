# Documentation for HNSW

## What is HNSW?

An **HNSW index** is a data structure for fast **approximate nearest-neighbor search** over vectors.

HNSW stands for **Hierarchical Navigable Small World**. It organizes embedding vectors into a multi-layer graph:

- Each vector is a node.
- Similar vectors are connected by edges.
- Upper layers contain fewer nodes and enable large jumps through the vector space.
- Lower layers contain more nodes and support fine-grained searching.

When you submit a query vector, HNSW navigates from coarse upper layers down to detailed lower layers, following increasingly similar vectors. This avoids comparing the query against every stored vector.

In the quoted phrase:

- **Lucene** retrieves documents containing matching words or terms: lexical retrieval.
- **HNSW** retrieves documents whose embeddings are close to the query embedding: semantic retrieval.

For example, a query for **“ways to reduce automobile fuel use”** might semantically retrieve a document about **“improving car mileage”**, even though the wording differs.

HNSW is fast and usually highly accurate, but it is *approximate*: it may occasionally miss the mathematically closest vector in exchange for much lower search latency. Many vector databases use HNSW internally; it is an indexing algorithm, not necessarily a database itself.