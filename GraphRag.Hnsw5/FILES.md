# GraphRag.Hnsw5 – Description des fichiers

Même base que `GraphRag.Hnsw4`, avec en plus un **pool d'index** (`HnswIndexPool.cs`).

## Fichiers racine

| Fichier | Description |
|---|---|
| `HnswIndex.cs` | Index HNSW thread-safe (ajout, recherche). |
| `HnswIndexDelete.cs` | Suppression de nœuds. |
| `HnswIndexSave.cs` | Sauvegarde/chargement. |
| `HnswIndexPool.cs` | Pool/gestion de plusieurs index. |
| `HnswOptions.cs` | Paramètres de l'index. |
| `HnswSearchResult.cs` | Résultat de recherche. |
| `HnswRebuildResult.cs` | Résultat d'une reconstruction. |
| `HnswLoadLimits.cs` | Limites de sécurité au chargement. |
| `HnswBinaryWriter.cs` / `HnswBinaryReader.cs` | Écriture / lecture du format binaire. |
| `Crc32.cs` | Somme de contrôle CRC32. |
| `VectorNormalization.cs` | Utilitaires de normalisation. |
| `Delete.md` | Documentation de la suppression. |
| `FILE_FORMAT.md` | Spécification du format de fichier. |
| `README.md` | Documentation générale. |

## Sous-dossiers

| Fichier | Description |
|---|---|
| `Codecs/JsonValueCodec.cs`, `Utf8StringValueCodec.cs` | Codecs de valeurs (JSON, UTF-8). |
| `Distances/CosineDistance.cs`, `EuclideanDistance.cs` | Distances de base. |
| `Distances/CosineDistanceWithVector.cs`, `EuclideanDistanceWithVector.cs` | Variantes vectorisées. |
| `Distances/NormalizedCosineDistanceWithVector.cs` | Cosinus pour vecteurs normalisés. |
| `Distances/SquaredEuclideanDistanceWithVector.cs` | Distance euclidienne au carré. |
| `Distances/VectorDistanceHelpers.cs` | Utilitaires communs. |
| `Interfaces/IDistanceMetric.cs`, `IHnswValueCodec.cs`, `IVectorPreprocessor.cs` | Contrats (métrique, codec, préprocesseur). |
| `VectorPreprocessors/NoOpVectorPreprocessor.cs` | Préprocesseur sans effet. |
| `VectorPreprocessors/UnitLengthVectorPreprocessor.cs` | Normalisation à longueur unitaire. |
