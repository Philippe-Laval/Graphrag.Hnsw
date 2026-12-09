# GraphRag.Hnsw – Description des fichiers

Bibliothèque .NET d'index HNSW (Hierarchical Navigable Small World) en mémoire, thread-safe, pour la recherche de plus proches voisins.

## Structure

```
GraphRag.Hnsw/
├── GraphRag.Hnsw.csproj
├── README.md
├── HnswIndex.cs
├── HnswOptions.cs
├── HnswSearchResult.cs
├── Distances/
│   ├── CosineDistance.cs
│   └── EuclideanDistance.cs
└── Interfaces/
	└── IDistanceMetric.cs
```

## Fichiers

| Fichier | Description |
|---|---|
| `GraphRag.Hnsw.csproj` | Fichier de projet (.NET 11). |
| `README.md` | Documentation générale du projet. |
| `HnswIndex.cs` | Classe `HnswIndex<T>` : index HNSW en mémoire. Recherches concurrentes, mutations sérialisées via `ReaderWriterLockSlim`. Les vecteurs sont copiés à l'insertion. Expose `Dimensions`, `Count`, `Add(value, vector)` et la recherche des plus proches voisins. Implémente `IDisposable`. |
| `HnswOptions.cs` | Record `HnswOptions` : paramètres de l'index (`M`=16, `EfConstruction`=200, `DefaultEfSearch`=64, `MaximumLevel`=32, `RandomSeed`=42) et méthode interne `Validate()`. |
| `HnswSearchResult.cs` | Record struct `HnswSearchResult<T>(NodeId, Value, Distance)` : résultat d'une recherche. |
| `Interfaces/IDistanceMetric.cs` | Interface `IDistanceMetric` : `Distance(left, right)` doit renvoyer une valeur finie et positive ; plus petit = plus similaire. |
| `Distances/CosineDistance.cs` | Implémentation de `IDistanceMetric` : distance cosinus. |
| `Distances/EuclideanDistance.cs` | Implémentation de `IDistanceMetric` : distance euclidienne. |
