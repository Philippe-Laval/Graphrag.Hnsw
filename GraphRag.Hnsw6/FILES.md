# GraphRag.Hnsw6 – Description des fichiers

Version la plus complète : base de `GraphRag.Hnsw5` avec en plus un **magasin résilient aux crashs**, un **constructeur en masse**, du **sharding** et des **benchmarks de rappel**.

## Fichiers racine

| Fichier | Description |
|---|---|
| `HnswIndex.cs` | Index HNSW thread-safe (ajout, recherche). |
| `HnswIndexDelete.cs` | Suppression de nœuds. |
| `HnswIndexSave.cs` | Sauvegarde/chargement. |
| `HnswIndexPool.cs` | Pool d'index. |
| `HnswBulkBuilder.cs` | Construction d'index en masse. |
| `CrashSafeHnswStore.cs` | Stockage persistant sûr en cas de crash. |
| `RecoveryAtStartup.cs` | Récupération au démarrage. |
| `HnswOptions.cs` | Paramètres de l'index. |
| `HnswSearchResult.cs` | Résultat de recherche. |
| `HnswRebuildResult.cs` | Résultat d'une reconstruction. |
| `HnswLoadLimits.cs` | Limites de sécurité au chargement. |
| `HnswBinaryWriter.cs` / `HnswBinaryReader.cs` | Écriture / lecture du format binaire. |
| `Crc32.cs` | Somme de contrôle CRC32. |
| `VectorNormalization.cs` | Utilitaires de normalisation. |
| `Delete.md`, `FILE_FORMAT.md`, `README.md` | Documentation (suppression, format de fichier, général). |

## Benchmarks/

| Fichier | Description |
|---|---|
| `BenchmarkDocument.cs` | Document de test. |
| `BenchmarkQuery.cs` | Requête de test. |
| `BenchmarkGroundTruth.cs` | Vérité terrain des résultats attendus. |
| `ExactVectorIndex.cs` | Index exact (force brute) de référence. |
| `ExactSearchResult.cs` | Résultat de la recherche exacte. |
| `HnswBenchmarkConfiguration.cs` | Configuration d'un benchmark. |
| `HnswConfigurationGrid.cs` | Grille de configurations à tester. |
| `HnswRecallBenchmark.cs` | Exécution du benchmark de rappel. |
| `HnswBenchmarkResult.cs` | Résultat d'un benchmark. |
| `HnswBenchmarkSelection.cs` | Sélection de la meilleure configuration. |
| `HnswBenchmarkCsv.cs` | Export CSV. |
| `RecallCalculator.cs` | Calcul du rappel. |

## Sharding/

| Fichier | Description |
|---|---|
| `ShardedHnswIndex.cs` | Index réparti sur plusieurs shards. |
| `InProcessHnswShard.cs` | Shard hébergé dans le processus. |
| `StableHashShardRouter.cs` | Routage stable par hachage. |
| `ShardedNodeId.cs` | Identifiant de nœud incluant le shard. |
| `ShardedSearchResult.cs` / `ShardedSearchResponse.cs` | Résultat / réponse d'une recherche répartie. |
| `ShardFailureMode.cs` | Politique en cas d'échec d'un shard. |
| `HnswShardException.cs` | Exception liée aux shards. |

## Autres sous-dossiers

| Fichier | Description |
|---|---|
| `Codecs/JsonValueCodec.cs`, `Utf8StringValueCodec.cs` | Codecs de valeurs. |
| `Distances/CosineDistance.cs`, `EuclideanDistance.cs` | Distances de base. |
| `Distances/CosineDistanceWithVector.cs`, `EuclideanDistanceWithVector.cs` | Variantes vectorisées. |
| `Distances/NormalizedCosineDistanceWithVector.cs` | Cosinus pour vecteurs normalisés. |
| `Distances/SquaredEuclideanDistanceWithVector.cs` | Distance euclidienne au carré. |
| `Distances/VectorDistanceHelpers.cs` | Utilitaires communs. |
| `Interfaces/IDistanceMetric.cs`, `IHnswValueCodec.cs`, `IVectorPreprocessor.cs` | Contrats métrique / codec / préprocesseur. |
| `Interfaces/IHnswShard.cs`, `IShardRouter.cs` | Contrats de shard et de routeur. |
| `VectorPreprocessors/NoOpVectorPreprocessor.cs`, `UnitLengthVectorPreprocessor.cs` | Préprocesseurs de vecteurs. |
