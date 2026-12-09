# You said that IHnswShard can be also implemented using gRPC since it has an asynchronous interface. Could you implement this using C# and asp.net core ?

Yes. The cleanest design is to keep `IHnswShard<T>` in your application layer and implement it with a generated gRPC client. The remote service serializes `T` through the existing `IHnswValueCodec<T>`.

ASP.NET Core gRPC uses protobuf contracts and generated service/client types. Server services are registered with `AddGrpc` and mapped with `MapGrpcService`; clients can be managed through `AddGrpcClient`, which integrates with `HttpClientFactory`. Deadlines and cancellation should be propagated on remote calls. [Microsoft Learn](https://learn.microsoft.com/en-us/aspnet/core/tutorials/grpc/grpc-start?view=aspnetcore-10.0\&utm_source=chatgpt.com)

## Project structure

```text
VectorSearch.sln
├── VectorSearch.Core
│   ├── HnswIndex.cs
│   ├── IHnswShard.cs
│   └── codecs and metrics
├── VectorSearch.Grpc
│   └── Protos/hnsw_shard.proto
├── VectorSearch.ShardServer
│   ├── HnswShardGrpcService.cs
│   └── Program.cs
└── VectorSearch.Client
    ├── GrpcHnswShard.cs
    └── Program.cs
```

---

# 1. Protobuf contract

Create `Protos/hnsw_shard.proto` in a shared contract project:

```protobuf
syntax = "proto3";

option csharp_namespace = "VectorSearch.Grpc";

package vectorsearch.hnsw.v1;

service HnswShardService {
  rpc Add(AddRequest) returns (AddResponse);
  rpc Delete(DeleteRequest) returns (MutationResponse);
  rpc Restore(RestoreRequest) returns (MutationResponse);
  rpc Search(SearchRequest) returns (SearchResponse);
  rpc GetStatistics(GetStatisticsRequest) returns (GetStatisticsResponse);
  rpc Save(SaveRequest) returns (SaveResponse);
}

message AddRequest {
  bytes value = 1;
  repeated float vector = 2;
}

message AddResponse {
  int32 local_node_id = 1;
}

message DeleteRequest {
  int32 local_node_id = 1;
}

message RestoreRequest {
  int32 local_node_id = 1;
}

message MutationResponse {
  bool changed = 1;
}

message SearchRequest {
  repeated float query = 1;
  int32 k = 2;

  // Zero means the server should use the index default.
  int32 ef_search = 3;
}

message SearchResponse {
  repeated SearchResult results = 1;
}

message SearchResult {
  int32 local_node_id = 1;
  bytes value = 2;
  float distance = 3;
}

message GetStatisticsRequest {
}

message GetStatisticsResponse {
  int32 total_count = 1;
  int32 active_count = 2;
  int32 deleted_count = 3;
  int32 dimensions = 4;
}

message SaveRequest {
}

message SaveResponse {
}
```

`repeated float` uses protobuf’s packed numeric representation, so the vector is not encoded as one tagged field per component.

---

# 2. Shared gRPC project

## `VectorSearch.Grpc.csproj`

```xml
<Project Sdk="Microsoft.NET.Sdk">

  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
  </PropertyGroup>

  <ItemGroup>
    <PackageReference
      Include="Google.Protobuf"
      Version="3.*" />

    <PackageReference
      Include="Grpc.Tools"
      Version="2.*"
      PrivateAssets="All" />

    <PackageReference
      Include="Grpc.Core.Api"
      Version="2.*" />
  </ItemGroup>

  <ItemGroup>
    <Protobuf
      Include="Protos/hnsw_shard.proto"
      GrpcServices="Both" />
  </ItemGroup>

</Project>
```

For reproducible production builds, replace wildcard package versions with versions pinned by your central package-management file or lock file.

---

# 3. Existing shard interface

The client implementation will implement the interface from the earlier sharding design:

```csharp
namespace VectorSearch.Sharding;

public interface IHnswShard<T> : IAsyncDisposable
{
    string Name { get; }

    ValueTask<int> AddAsync(
        T value,
        ReadOnlyMemory<float> vector,
        CancellationToken cancellationToken = default);

    ValueTask<bool> DeleteAsync(
        int localNodeId,
        CancellationToken cancellationToken = default);

    ValueTask<bool> RestoreAsync(
        int localNodeId,
        CancellationToken cancellationToken = default);

    ValueTask<IReadOnlyList<HnswSearchResult<T>>> SearchAsync(
        ReadOnlyMemory<float> query,
        int k,
        int? efSearch = null,
        CancellationToken cancellationToken = default);

    ValueTask<int> GetActiveCountAsync(
        CancellationToken cancellationToken = default);

    ValueTask SaveAsync(
        CancellationToken cancellationToken = default);
}
```

---

# 4. Server-side shard service

This service wraps one `HnswIndex<T>` instance.

```csharp
using Google.Protobuf;
using Grpc.Core;
using VectorSearch.Grpc;

namespace VectorSearch.ShardServer;

public sealed class HnswShardGrpcService<T> :
    HnswShardService.HnswShardServiceBase
{
    private readonly HnswIndex<T> _index;
    private readonly IHnswValueCodec<T> _valueCodec;
    private readonly string _persistencePath;
    private readonly ILogger<HnswShardGrpcService<T>> _logger;

    public HnswShardGrpcService(
        HnswIndex<T> index,
        IHnswValueCodec<T> valueCodec,
        string persistencePath,
        ILogger<HnswShardGrpcService<T>> logger)
    {
        ArgumentNullException.ThrowIfNull(index);
        ArgumentNullException.ThrowIfNull(valueCodec);
        ArgumentException.ThrowIfNullOrWhiteSpace(persistencePath);
        ArgumentNullException.ThrowIfNull(logger);

        _index = index;
        _valueCodec = valueCodec;
        _persistencePath = Path.GetFullPath(persistencePath);
        _logger = logger;
    }

    public override Task<AddResponse> Add(
        AddRequest request,
        ServerCallContext context)
    {
        ArgumentNullException.ThrowIfNull(request);

        try
        {
            context.CancellationToken.ThrowIfCancellationRequested();

            if (request.Value.IsEmpty)
            {
                throw new RpcException(
                    new Status(
                        StatusCode.InvalidArgument,
                        "The value payload must not be empty."));
            }

            ValidateDimensions(
                request.Vector.Count,
                "vector");

            T value;

            try
            {
                value = _valueCodec.Decode(
                    request.Value.Span);
            }
            catch (Exception exception)
                when (exception is not RpcException &&
                      exception is not OperationCanceledException)
            {
                throw new RpcException(
                    new Status(
                        StatusCode.InvalidArgument,
                        $"The value payload could not be decoded: " +
                        exception.Message));
            }

            float[] vector = request.Vector.ToArray();

            int nodeId = _index.Add(
                value,
                vector);

            return Task.FromResult(
                new AddResponse
                {
                    LocalNodeId = nodeId
                });
        }
        catch (RpcException)
        {
            throw;
        }
        catch (OperationCanceledException)
            when (context.CancellationToken.IsCancellationRequested)
        {
            throw new RpcException(
                new Status(
                    StatusCode.Cancelled,
                    "The operation was cancelled."));
        }
        catch (ArgumentException exception)
        {
            throw new RpcException(
                new Status(
                    StatusCode.InvalidArgument,
                    exception.Message));
        }
        catch (Exception exception)
        {
            _logger.LogError(
                exception,
                "Failed to add a vector to the HNSW shard.");

            throw new RpcException(
                new Status(
                    StatusCode.Internal,
                    "The shard could not add the vector."));
        }
    }

    public override Task<MutationResponse> Delete(
        DeleteRequest request,
        ServerCallContext context)
    {
        context.CancellationToken.ThrowIfCancellationRequested();

        if (request.LocalNodeId < 0)
        {
            throw new RpcException(
                new Status(
                    StatusCode.InvalidArgument,
                    "The node ID must not be negative."));
        }

        bool changed = _index.Delete(
            request.LocalNodeId);

        return Task.FromResult(
            new MutationResponse
            {
                Changed = changed
            });
    }

    public override Task<MutationResponse> Restore(
        RestoreRequest request,
        ServerCallContext context)
    {
        context.CancellationToken.ThrowIfCancellationRequested();

        if (request.LocalNodeId < 0)
        {
            throw new RpcException(
                new Status(
                    StatusCode.InvalidArgument,
                    "The node ID must not be negative."));
        }

        bool changed = _index.Restore(
            request.LocalNodeId);

        return Task.FromResult(
            new MutationResponse
            {
                Changed = changed
            });
    }

    public override Task<SearchResponse> Search(
        SearchRequest request,
        ServerCallContext context)
    {
        ArgumentNullException.ThrowIfNull(request);

        try
        {
            context.CancellationToken.ThrowIfCancellationRequested();

            ValidateDimensions(
                request.Query.Count,
                "query");

            if (request.K <= 0)
            {
                throw new RpcException(
                    new Status(
                        StatusCode.InvalidArgument,
                        "K must be positive."));
            }

            if (request.EfSearch < 0)
            {
                throw new RpcException(
                    new Status(
                        StatusCode.InvalidArgument,
                        "EfSearch must not be negative."));
            }

            int? efSearch = request.EfSearch == 0
                ? null
                : request.EfSearch;

            float[] query = request.Query.ToArray();

            IReadOnlyList<HnswSearchResult<T>> results =
                _index.Search(
                    query,
                    request.K,
                    efSearch);

            var response = new SearchResponse();

            foreach (HnswSearchResult<T> result in results)
            {
                context.CancellationToken
                    .ThrowIfCancellationRequested();

                byte[] encodedValue =
                    _valueCodec.Encode(result.Value)
                    ?? throw new InvalidOperationException(
                        "The value codec returned null.");

                response.Results.Add(
                    new SearchResult
                    {
                        LocalNodeId = result.NodeId,
                        Value = ByteString.CopyFrom(
                            encodedValue),
                        Distance = result.Distance
                    });
            }

            return Task.FromResult(response);
        }
        catch (RpcException)
        {
            throw;
        }
        catch (OperationCanceledException)
            when (context.CancellationToken.IsCancellationRequested)
        {
            throw new RpcException(
                new Status(
                    StatusCode.Cancelled,
                    "The search was cancelled."));
        }
        catch (ArgumentException exception)
        {
            throw new RpcException(
                new Status(
                    StatusCode.InvalidArgument,
                    exception.Message));
        }
        catch (Exception exception)
        {
            _logger.LogError(
                exception,
                "Failed to search the HNSW shard.");

            throw new RpcException(
                new Status(
                    StatusCode.Internal,
                    "The shard search failed."));
        }
    }

    public override Task<GetStatisticsResponse> GetStatistics(
        GetStatisticsRequest request,
        ServerCallContext context)
    {
        context.CancellationToken.ThrowIfCancellationRequested();

        return Task.FromResult(
            new GetStatisticsResponse
            {
                TotalCount = _index.Count,
                ActiveCount = _index.ActiveCount,
                DeletedCount = _index.DeletedCount,
                Dimensions = _index.Dimensions
            });
    }

    public override Task<SaveResponse> Save(
        SaveRequest request,
        ServerCallContext context)
    {
        try
        {
            context.CancellationToken.ThrowIfCancellationRequested();

            _index.Save(
                _persistencePath,
                _valueCodec);

            return Task.FromResult(
                new SaveResponse());
        }
        catch (OperationCanceledException)
            when (context.CancellationToken.IsCancellationRequested)
        {
            throw new RpcException(
                new Status(
                    StatusCode.Cancelled,
                    "The save was cancelled."));
        }
        catch (Exception exception)
        {
            _logger.LogError(
                exception,
                "Failed to save HNSW shard to {Path}.",
                _persistencePath);

            throw new RpcException(
                new Status(
                    StatusCode.Internal,
                    "The shard could not be saved."));
        }
    }

    private void ValidateDimensions(
        int actualDimensions,
        string parameterName)
    {
        if (actualDimensions != _index.Dimensions)
        {
            throw new RpcException(
                new Status(
                    StatusCode.InvalidArgument,
                    $"The {parameterName} contains " +
                    $"{actualDimensions} dimensions; " +
                    $"{_index.Dimensions} were expected."));
        }
    }
}
```

## About the synchronous index calls

`HnswIndex<T>.Search` and `Add` are CPU-bound synchronous operations. The gRPC methods intentionally do not wrap them in `Task.Run`. Offloading every request to the thread pool usually just adds scheduling overhead.

Cancellation can be checked before and after the call, but immediate mid-search cancellation requires adding a `CancellationToken` parameter inside `HnswIndex.SearchLayer`.

---

# 5. Add cancellation inside `HnswIndex<T>`

To make remote deadlines responsive, add an optional token to `Search`.

```csharp
public IReadOnlyList<HnswSearchResult<T>> Search(
    ReadOnlySpan<float> query,
    int k,
    int? efSearch = null,
    CancellationToken cancellationToken = default)
```

Pass it to `SearchLayer`:

```csharp
List<NodeDistance> nearest = SearchLayer(
    preparedQuery,
    entryPoint,
    effectiveEfSearch,
    layer: 0,
    includeDeletedResults: false,
    workspace,
    cancellationToken);
```

Update `SearchLayer`:

```csharp
private List<NodeDistance> SearchLayer(
    ReadOnlySpan<float> query,
    int entryPointId,
    int ef,
    int layer,
    bool includeDeletedResults,
    SearchWorkspace workspace,
    CancellationToken cancellationToken = default)
{
    workspace.BeginSearch(_nodes.Count);

    PriorityQueue<int, float> candidates =
        workspace.Candidates;

    PriorityQueue<int, float> results =
        workspace.Results;

    List<NodeDistance> ordered =
        workspace.OrderedResults;

    float entryDistance = Distance(
        query,
        _nodes[entryPointId].Vector);

    workspace.TryVisit(entryPointId);
    candidates.Enqueue(entryPointId, entryDistance);

    Node entryNode = _nodes[entryPointId];

    if (includeDeletedResults || !entryNode.IsDeleted)
    {
        results.Enqueue(entryPointId, -entryDistance);
    }

    int cancellationCheckCounter = 0;

    while (candidates.TryDequeue(
               out int candidateId,
               out float candidateDistance))
    {
        if ((++cancellationCheckCounter & 63) == 0)
        {
            cancellationToken.ThrowIfCancellationRequested();
        }

        float worstResultDistance =
            GetWorstDistance(results);

        if (results.Count >= ef &&
            candidateDistance > worstResultDistance)
        {
            break;
        }

        Node candidate = _nodes[candidateId];

        if (layer > candidate.Level)
        {
            continue;
        }

        List<int> neighbors =
            candidate.Neighbors[layer];

        for (int i = 0; i < neighbors.Count; i++)
        {
            int neighborId = neighbors[i];

            if (!workspace.TryVisit(neighborId))
            {
                continue;
            }

            Node neighbor = _nodes[neighborId];

            float neighborDistance = Distance(
                query,
                neighbor.Vector);

            candidates.Enqueue(
                neighborId,
                neighborDistance);

            if (neighbor.IsDeleted &&
                !includeDeletedResults)
            {
                continue;
            }

            worstResultDistance =
                GetWorstDistance(results);

            if (results.Count < ef ||
                neighborDistance < worstResultDistance)
            {
                results.Enqueue(
                    neighborId,
                    -neighborDistance);

                if (results.Count > ef)
                {
                    results.Dequeue();
                }
            }
        }
    }

    cancellationToken.ThrowIfCancellationRequested();

    while (results.TryDequeue(
               out int nodeId,
               out float negativeDistance))
    {
        ordered.Add(
            new NodeDistance(
                nodeId,
                -negativeDistance));
    }

    ordered.Sort(static (left, right) =>
    {
        int comparison =
            left.Distance.CompareTo(right.Distance);

        return comparison != 0
            ? comparison
            : left.NodeId.CompareTo(right.NodeId);
    });

    return ordered;
}
```

Then use the server token:

```csharp
IReadOnlyList<HnswSearchResult<T>> results =
    _index.Search(
        query,
        request.K,
        efSearch,
        context.CancellationToken);
```

---

# 6. Concrete service for `MyDocument`

ASP.NET Core’s generated service registration works most simply with a non-generic service type.

```csharp
namespace VectorSearch.ShardServer;

public sealed class MyDocumentHnswShardService :
    HnswShardGrpcService<MyDocument>
{
    public MyDocumentHnswShardService(
        HnswIndex<MyDocument> index,
        IHnswValueCodec<MyDocument> valueCodec,
        HnswShardServerOptions options,
        ILogger<MyDocumentHnswShardService> logger)
        : base(
            index,
            valueCodec,
            options.PersistencePath,
            logger)
    {
    }
}
```

The base service must no longer be `sealed`:

```csharp
public class HnswShardGrpcService<T> :
    HnswShardService.HnswShardServiceBase
```

Server options:

```csharp
namespace VectorSearch.ShardServer;

public sealed class HnswShardServerOptions
{
    public const string SectionName = "HnswShard";

    public required string PersistencePath { get; init; }

    public int Dimensions { get; init; } = 768;
}
```

---

# 7. ASP.NET Core server configuration

## Server `.csproj`

```xml
<Project Sdk="Microsoft.NET.Sdk.Web">

  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
  </PropertyGroup>

  <ItemGroup>
    <ProjectReference
      Include="../VectorSearch.Core/VectorSearch.Core.csproj" />

    <ProjectReference
      Include="../VectorSearch.Grpc/VectorSearch.Grpc.csproj" />
  </ItemGroup>

  <ItemGroup>
    <PackageReference
      Include="Grpc.AspNetCore"
      Version="2.*" />

    <PackageReference
      Include="Grpc.AspNetCore.Server.Reflection"
      Version="2.*" />
  </ItemGroup>

</Project>
```

## `appsettings.json`

Each process normally hosts one shard:

```json
{
  "HnswShard": {
    "PersistencePath": "data/shard-0.hnsw",
    "Dimensions": 768
  },
  "Kestrel": {
    "Endpoints": {
      "Grpc": {
        "Url": "https://0.0.0.0:7100",
        "Protocols": "Http2"
      }
    }
  }
}
```

ASP.NET Core gRPC runs through the ASP.NET Core hosting stack, with Kestrel as the usual server. [Microsoft Learn](https://learn.microsoft.com/en-us/aspnet/core/grpc/?view=aspnetcore-10.0\&utm_source=chatgpt.com)

## `Program.cs`

```csharp
using VectorSearch;
using VectorSearch.ShardServer;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddGrpc(options =>
{
    options.EnableDetailedErrors =
        builder.Environment.IsDevelopment();

    options.MaxReceiveMessageSize =
        16 * 1024 * 1024;

    options.MaxSendMessageSize =
        16 * 1024 * 1024;
});

if (builder.Environment.IsDevelopment())
{
    builder.Services.AddGrpcReflection();
}

HnswShardServerOptions shardOptions =
    builder.Configuration
        .GetRequiredSection(
            HnswShardServerOptions.SectionName)
        .Get<HnswShardServerOptions>()
    ?? throw new InvalidOperationException(
        "The HNSW shard configuration is missing.");

builder.Services.AddSingleton(shardOptions);

builder.Services.AddSingleton<
    IHnswValueCodec<MyDocument>>(
    new JsonValueCodec<MyDocument>(
        ApplicationJsonContext.Default.MyDocument));

builder.Services.AddSingleton<
    IDistanceMetric,
    NormalizedCosineDistance>();

builder.Services.AddSingleton<IVectorPreprocessor>(
    UnitLengthVectorPreprocessor.Instance);

builder.Services.AddSingleton(
    serviceProvider =>
    {
        IHnswValueCodec<MyDocument> codec =
            serviceProvider.GetRequiredService<
                IHnswValueCodec<MyDocument>>();

        IDistanceMetric metric =
            serviceProvider.GetRequiredService<
                IDistanceMetric>();

        IVectorPreprocessor preprocessor =
            serviceProvider.GetRequiredService<
                IVectorPreprocessor>();

        string persistencePath =
            Path.GetFullPath(
                shardOptions.PersistencePath);

        if (File.Exists(persistencePath))
        {
            return HnswIndex<MyDocument>.Load(
                persistencePath,
                metric,
                preprocessor,
                codec);
        }

        return new HnswIndex<MyDocument>(
            shardOptions.Dimensions,
            metric,
            new HnswOptions
            {
                M = 16,
                EfConstruction = 300,
                DefaultEfSearch = 100,
                RandomSeed = 42
            },
            preprocessor);
    });

builder.Services.AddSingleton<
    MyDocumentHnswShardService>();

var app = builder.Build();

app.MapGrpcService<
    MyDocumentHnswShardService>();

if (app.Environment.IsDevelopment())
{
    app.MapGrpcReflectionService();
}

app.MapGet(
    "/health",
    () => Results.Ok(
        new
        {
            status = "healthy"
        }));

await app.RunAsync();
```

A service is exposed by adding it to the routing pipeline with `MapGrpcService`. [Microsoft Learn](https://learn.microsoft.com/en-us/aspnet/core/grpc/services?view=aspnetcore-10.0\&utm_source=chatgpt.com)

---

# 8. Remote `IHnswShard<T>` client implementation

```csharp
using Google.Protobuf;
using Grpc.Core;
using VectorSearch.Grpc;

namespace VectorSearch.Sharding;

public sealed class GrpcHnswShard<T> : IHnswShard<T>
{
    private readonly HnswShardService.HnswShardServiceClient _client;
    private readonly IHnswValueCodec<T> _valueCodec;
    private readonly TimeSpan _defaultDeadline;

    private bool _disposed;

    public GrpcHnswShard(
        string name,
        HnswShardService.HnswShardServiceClient client,
        IHnswValueCodec<T> valueCodec,
        TimeSpan? defaultDeadline = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(client);
        ArgumentNullException.ThrowIfNull(valueCodec);

        Name = name;
        _client = client;
        _valueCodec = valueCodec;
        _defaultDeadline =
            defaultDeadline ?? TimeSpan.FromSeconds(10);

        if (_defaultDeadline <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(
                nameof(defaultDeadline));
        }
    }

    public string Name { get; }

    public async ValueTask<int> AddAsync(
        T value,
        ReadOnlyMemory<float> vector,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        byte[] encodedValue =
            _valueCodec.Encode(value)
            ?? throw new InvalidOperationException(
                "The value codec returned null.");

        var request = new AddRequest
        {
            Value = ByteString.CopyFrom(encodedValue)
        };

        request.Vector.Add(vector.Span);

        AddResponse response =
            await _client.AddAsync(
                request,
                deadline: CreateDeadline(),
                cancellationToken: cancellationToken);

        return response.LocalNodeId;
    }

    public async ValueTask<bool> DeleteAsync(
        int localNodeId,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        if (localNodeId < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(localNodeId));
        }

        MutationResponse response =
            await _client.DeleteAsync(
                new DeleteRequest
                {
                    LocalNodeId = localNodeId
                },
                deadline: CreateDeadline(),
                cancellationToken: cancellationToken);

        return response.Changed;
    }

    public async ValueTask<bool> RestoreAsync(
        int localNodeId,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        if (localNodeId < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(localNodeId));
        }

        MutationResponse response =
            await _client.RestoreAsync(
                new RestoreRequest
                {
                    LocalNodeId = localNodeId
                },
                deadline: CreateDeadline(),
                cancellationToken: cancellationToken);

        return response.Changed;
    }

    public async ValueTask<
        IReadOnlyList<HnswSearchResult<T>>> SearchAsync(
        ReadOnlyMemory<float> query,
        int k,
        int? efSearch = null,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(k);

        if (efSearch is <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(efSearch));
        }

        var request = new SearchRequest
        {
            K = k,
            EfSearch = efSearch ?? 0
        };

        request.Query.Add(query.Span);

        SearchResponse response =
            await _client.SearchAsync(
                request,
                deadline: CreateDeadline(),
                cancellationToken: cancellationToken);

        var results =
            new HnswSearchResult<T>[
                response.Results.Count];

        for (int i = 0;
             i < response.Results.Count;
             i++)
        {
            SearchResult remoteResult =
                response.Results[i];

            T value;

            try
            {
                value = _valueCodec.Decode(
                    remoteResult.Value.Span);
            }
            catch (Exception exception)
                when (exception is not OutOfMemoryException)
            {
                throw new InvalidDataException(
                    $"Shard '{Name}' returned an invalid value " +
                    $"for node {remoteResult.LocalNodeId}.",
                    exception);
            }

            results[i] =
                new HnswSearchResult<T>(
                    remoteResult.LocalNodeId,
                    value,
                    remoteResult.Distance);
        }

        return results;
    }

    public async ValueTask<int> GetActiveCountAsync(
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        GetStatisticsResponse response =
            await _client.GetStatisticsAsync(
                new GetStatisticsRequest(),
                deadline: CreateDeadline(),
                cancellationToken: cancellationToken);

        return response.ActiveCount;
    }

    public async ValueTask SaveAsync(
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        _ = await _client.SaveAsync(
            new SaveRequest(),
            deadline: CreateDeadline(
                TimeSpan.FromMinutes(5)),
            cancellationToken: cancellationToken);
    }

    public ValueTask DisposeAsync()
    {
        // The generated client is normally managed by dependency injection
        // and doesn't own the underlying channel.
        _disposed = true;
        return ValueTask.CompletedTask;
    }

    private DateTime CreateDeadline(
        TimeSpan? overrideTimeout = null)
    {
        TimeSpan timeout =
            overrideTimeout ?? _defaultDeadline;

        return DateTime.UtcNow.Add(timeout);
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(
            _disposed,
            this);
    }
}
```

The .NET client API supports unary and streaming calls as well as deadlines; explicit deadlines prevent a failed remote shard call from waiting indefinitely. [Microsoft Learn](https://learn.microsoft.com/en-us/aspnet/core/grpc/client?view=aspnetcore-10.0\&utm_source=chatgpt.com)

---

# 9. Register generated clients with dependency injection

## Client `.csproj`

```xml
<Project Sdk="Microsoft.NET.Sdk">

  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
  </PropertyGroup>

  <ItemGroup>
    <ProjectReference
      Include="../VectorSearch.Core/VectorSearch.Core.csproj" />

    <ProjectReference
      Include="../VectorSearch.Grpc/VectorSearch.Grpc.csproj" />
  </ItemGroup>

  <ItemGroup>
    <PackageReference
      Include="Grpc.Net.ClientFactory"
      Version="2.*" />
  </ItemGroup>

</Project>
```

Register one generated client per shard using named clients:

```csharp
using Microsoft.Extensions.DependencyInjection;
using VectorSearch.Grpc;

var services = new ServiceCollection();

services.AddSingleton<
    IHnswValueCodec<MyDocument>>(
    new JsonValueCodec<MyDocument>(
        ApplicationJsonContext.Default.MyDocument));

services
    .AddGrpcClient<
        HnswShardService.HnswShardServiceClient>(
        "shard-0",
        options =>
        {
            options.Address =
                new Uri("https://localhost:7100");
        });

services
    .AddGrpcClient<
        HnswShardService.HnswShardServiceClient>(
        "shard-1",
        options =>
        {
            options.Address =
                new Uri("https://localhost:7101");
        });

services
    .AddGrpcClient<
        HnswShardService.HnswShardServiceClient>(
        "shard-2",
        options =>
        {
            options.Address =
                new Uri("https://localhost:7102");
        });

services
    .AddGrpcClient<
        HnswShardService.HnswShardServiceClient>(
        "shard-3",
        options =>
        {
            options.Address =
                new Uri("https://localhost:7103");
        });
```

`AddGrpcClient` centralizes client configuration and manages the underlying HTTP handler lifetime. [Microsoft Learn](https://learn.microsoft.com/en-us/aspnet/core/grpc/clientfactory?view=aspnetcore-10.0\&utm_source=chatgpt.com)

---

# 10. Create the remote shard collection

Use `IHttpClientFactory`-style generated client creation through `GrpcClientFactory`:

```csharp
using Grpc.Net.ClientFactory;
using Microsoft.Extensions.DependencyInjection;
using VectorSearch.Grpc;
using VectorSearch.Sharding;

ServiceProvider provider =
    services.BuildServiceProvider();

GrpcClientFactory grpcClientFactory =
    provider.GetRequiredService<
        GrpcClientFactory>();

IHnswValueCodec<MyDocument> codec =
    provider.GetRequiredService<
        IHnswValueCodec<MyDocument>>();

var shards =
    new List<IHnswShard<MyDocument>>();

for (int shardIndex = 0;
     shardIndex < 4;
     shardIndex++)
{
    string name = $"shard-{shardIndex}";

    HnswShardService.HnswShardServiceClient client =
        grpcClientFactory.CreateClient<
            HnswShardService.HnswShardServiceClient>(
            name);

    shards.Add(
        new GrpcHnswShard<MyDocument>(
            name,
            client,
            codec,
            defaultDeadline:
                TimeSpan.FromSeconds(5)));
}

await using var shardedIndex =
    new ShardedHnswIndex<MyDocument>(
        shards,
        router: new StableHashShardRouter(),
        maximumConcurrentShardSearches: 4,
        shardOversamplingFactor: 2,
        failureMode:
            ShardFailureMode.ReturnPartialResults);
```

---

# 11. Add and search through remote shards

```csharp
var document = new MyDocument(
    DocumentId: "document-123",
    Title: "Remote HNSW shard");

float[] embedding =
    GetDocumentEmbedding();

ShardedNodeId nodeId =
    await shardedIndex.AddAsync(
        routingKey: document.DocumentId,
        value: document,
        vector: embedding);

Console.WriteLine(
    $"Stored in shard {nodeId.ShardIndex}, " +
    $"node {nodeId.LocalNodeId}.");
```

Search:

```csharp
float[] queryEmbedding =
    GetQueryEmbedding();

using var cancellationSource =
    new CancellationTokenSource(
        TimeSpan.FromSeconds(3));

ShardedSearchResponse<MyDocument> response =
    await shardedIndex.SearchAsync(
        queryEmbedding,
        k: 10,
        efSearch: 120,
        cancellationSource.Token);

foreach (ShardedSearchResult<MyDocument> result
         in response.Results)
{
    Console.WriteLine(
        $"{result.Value.Title}: " +
        $"{result.Distance:F4}, " +
        $"shard={result.Id.ShardIndex}");
}

if (response.IsPartial)
{
    Console.WriteLine(
        "Unavailable shards: " +
        string.Join(
            ", ",
            response.FailedShards));
}
```

---

# 12. Optional batch ingestion with client streaming

For an initial bulk build, one unary `Add` call per vector introduces significant network overhead. Add a client-streaming method:

```protobuf
rpc AddBatch(stream AddRequest) returns (AddBatchResponse);

message AddBatchResponse {
  int64 added_count = 1;
  repeated int32 local_node_ids = 2;
}
```

Server implementation:

```csharp
public override async Task<AddBatchResponse> AddBatch(
    IAsyncStreamReader<AddRequest> requestStream,
    ServerCallContext context)
{
    var response = new AddBatchResponse();

    await foreach (AddRequest request in
                   requestStream.ReadAllAsync(
                       context.CancellationToken))
    {
        ValidateDimensions(
            request.Vector.Count,
            "vector");

        T value = _valueCodec.Decode(
            request.Value.Span);

        int nodeId = _index.Add(
            value,
            request.Vector.ToArray());

        response.LocalNodeIds.Add(nodeId);
        response.AddedCount++;
    }

    return response;
}
```

Client implementation:

```csharp
public async ValueTask<IReadOnlyList<int>> AddBatchAsync(
    IEnumerable<(T Value, float[] Vector)> values,
    CancellationToken cancellationToken = default)
{
    ArgumentNullException.ThrowIfNull(values);

    using AsyncClientStreamingCall<
        AddRequest,
        AddBatchResponse> call =
        _client.AddBatch(
            deadline: DateTime.UtcNow.AddMinutes(30),
            cancellationToken: cancellationToken);

    foreach ((T value, float[] vector) in values)
    {
        byte[] encodedValue =
            _valueCodec.Encode(value);

        var request = new AddRequest
        {
            Value = ByteString.CopyFrom(
                encodedValue)
        };

        request.Vector.Add(vector);

        await call.RequestStream.WriteAsync(
            request,
            cancellationToken);
    }

    await call.RequestStream.CompleteAsync();

    AddBatchResponse response =
        await call.ResponseAsync;

    return response.LocalNodeIds.ToArray();
}
```

For the initial production build, it is still usually faster to build each shard locally beside its data, persist the completed index, and deploy the snapshot. Streaming ingestion is more useful when the source data cannot be colocated with the shard process.

---

# 13. Production considerations

Use TLS between shard clients and servers. Add authentication through client certificates, bearer tokens, or an infrastructure service identity. Configure maximum message sizes based on vector dimensionality and encoded value size rather than leaving them unlimited.

Do not automatically retry `Add` unless the operation has an idempotency key. A timeout can occur after the server committed the insertion but before the client received the response; blindly retrying could create a duplicate node.

A production `AddRequest` should therefore include:

```protobuf
string operation_id = 3;
```

The server can keep a durable operation-ID → node-ID table and return the existing result when the same operation is retried.

Search is naturally safe to retry because it is read-only. Delete and restore are also effectively idempotent because repeated calls converge on the same logical state.

Finally, save operations should normally be controlled by the shard itself—periodically or after a write threshold—rather than exposed to every application client. The `Save` RPC is useful for administration but should be protected by authorization.
