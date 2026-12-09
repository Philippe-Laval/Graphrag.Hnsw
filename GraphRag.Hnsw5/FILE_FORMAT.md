The cleanest design is to persist the graph separately from application-specific values, using a pluggable codec for T.

The format below provides:
A fixed magic header.
An explicit format version.
Explicit little-endian encoding.
Distance-metric identification.
Persisted HNSW configuration and PRNG state.
Node vectors, values, hierarchy levels, and adjacency lists.
CRC-32 corruption detection.
Defensive limits when loading untrusted or damaged files.
Atomic-style save-to-temp-then-replace for file paths.


Version 1 binary layout
8 bytes   Magic: "HNSWIDX\0"
UInt32    Format version
UInt32    Feature flags
String    Distance metric persistent ID

Int32     Dimensions
Int32     M
Int32     EfConstruction
Int32     DefaultEfSearch
Int32     MaximumLevel
Int32     RandomSeed
UInt64    PRNG state

Int32     Entry-point node ID
Int32     Maximum graph level
Int32     Node count

Repeated node records:
    Int32     Node ID
    Int32     Node level

    Int32     Encoded value byte length
    Byte[]    Encoded value

    Int32     Vector dimension count
    Single[]  Vector components

    Int32     Layer count
    Repeated layer records:
        Int32   Neighbor count
        Int32[] Neighbor node IDs

UInt32    CRC-32 of every preceding byte


Note : When the layout changes incompatibly, increment PersistenceVersion. 
Do not silently reinterpret old fields; add a version-specific reader or migration path.


Version 2 binary layout
8 bytes   Magic: "HNSWIDX\0"
UInt32    Format version: 2
UInt32    Feature flags
String    Distance metric persistent ID

Int32     Dimensions
Int32     M
Int32     EfConstruction
Int32     DefaultEfSearch
Int32     MaximumLevel
Int32     RandomSeed
UInt64    PRNG state

Int32     Entry-point node ID
Int32     Maximum graph level
Int32     Node count

Repeated node records:
    Int32     Node ID
    Int32     Node level
    Boolean   IsDeleted

    Int32     Encoded value byte length
    Byte[]    Encoded value

    Int32     Vector dimension count
    Single[]  Vector components

    Int32     Layer count
    Repeated layer records:
        Int32   Neighbor count
        Int32[] Neighbor node IDs

UInt32    CRC-32



Version 3 binary layout
8 bytes   Magic: "HNSWIDX\0"
UInt32    Format version: 3
UInt32    Feature flags
String    Distance metric persistent ID
String    Vector preprocessor persistent ID

Int32     Dimensions
Int32     M
Int32     EfConstruction
Int32     DefaultEfSearch
Int32     MaximumLevel
Int32     RandomSeed
UInt64    PRNG state

Int32     Entry-point node ID
Int32     Maximum graph level
Int32     Node count

Repeated node records:
    Int32     Node ID
    Int32     Node level
    Boolean   IsDeleted

    Int32     Encoded value byte length
    Byte[]    Encoded value

    Int32     Vector dimension count
    Single[]  Vector components

    Int32     Layer count
    Repeated layer records:
        Int32   Neighbor count
        Int32[] Neighbor node IDs

UInt32    CRC-32