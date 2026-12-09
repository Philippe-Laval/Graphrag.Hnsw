# GraphRag.Hnsw4 – Description des fichiers

Même structure de fichiers que `GraphRag.Hnsw3` (index HNSW avec persistance, suppression/reconstruction, préprocesseurs de vecteurs, métriques optimisées), avec une implémentation révisée.

## Fichiers racine

| Fichier | Description |
|---|---|
| `HnswIndex.cs` | Index HNSW thread-safe (ajout, recherche). |
| `HnswIndexDelete.cs` | Suppression de nœuds. |
| `HnswIndexSave.cs` | Sauvegarde/chargement. |
| `HnswOptions.cs` | Paramètres de l'index. |
| `HnswSearchResult.cs` | Résultat de recherche. |
| `HnswRebuildResult.cs` | Résultat d'une reconstruction de l'index. |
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
| `Codecs/JsonValueCodec.cs` | Codec JSON des valeurs. |
| `Codecs/Utf8StringValueCodec.cs` | Codec UTF-8 pour `string`. |
| `Distances/CosineDistance.cs`, `EuclideanDistance.cs` | Distances de base. |
| `Distances/CosineDistanceWithVector.cs`, `EuclideanDistanceWithVector.cs` | Variantes vectorisées. |
| `Distances/NormalizedCosineDistanceWithVector.cs` | Cosinus pour vecteurs normalisés. |
| `Distances/SquaredEuclideanDistanceWithVector.cs` | Distance euclidienne au carré. |
| `Distances/VectorDistanceHelpers.cs` | Utilitaires communs. |
| `Interfaces/IDistanceMetric.cs` | Contrat de métrique. |
| `Interfaces/IHnswValueCodec.cs` | Contrat de codec de valeurs. |
| `Interfaces/IVectorPreprocessor.cs` | Contrat de préprocesseur. |
| `VectorPreprocessors/NoOpVectorPreprocessor.cs` | Préprocesseur sans effet. |
| `VectorPreprocessors/UnitLengthVectorPreprocessor.cs` | Normalisation à longueur unitaire. |
