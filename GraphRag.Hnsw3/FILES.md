# GraphRag.Hnsw3 – Description des fichiers

Évolution de `GraphRag.Hnsw2` : ajoute la **suppression**, la **reconstruction**, des **préprocesseurs de vecteurs** et des métriques optimisées.

## Fichiers racine

| Fichier | Description |
|---|---|
| `HnswIndex.cs` | Index HNSW thread-safe (ajout, recherche). |
| `HnswIndexDelete.cs` | Suppression de nœuds. |
| `HnswIndexSave.cs` | Sauvegarde/chargement. |
| `HnswOptions.cs` | Paramètres de l'index. |
| `HnswSearchResult.cs` | Résultat de recherche. |
| `HnswRebuildResult.cs` | Résultat d'une reconstruction (compactage) de l'index. |
| `HnswLoadLimits.cs` | Limites de sécurité au chargement. |
| `HnswBinaryWriter.cs` / `HnswBinaryReader.cs` | Écriture / lecture du format binaire. |
| `Crc32.cs` | Somme de contrôle CRC32. |
| `VectorNormalization.cs` | Utilitaires de normalisation de vecteurs. |
| `Delete.md` | Documentation de la suppression. |
| `FILE_FORMAT.md` | Spécification du format de fichier. |
| `README.md` | Documentation générale. |

## Sous-dossiers

| Fichier | Description |
|---|---|
| `Codecs/JsonValueCodec.cs` | Codec JSON des valeurs. |
| `Codecs/Utf8StringValueCodec.cs` | Codec UTF-8 pour `string`. |
| `Distances/CosineDistance.cs` | Distance cosinus. |
| `Distances/EuclideanDistance.cs` | Distance euclidienne. |
| `Distances/CosineDistanceWithVector.cs` | Cosinus sur vecteurs (variante vectorisée). |
| `Distances/EuclideanDistanceWithVector.cs` | Euclidienne sur vecteurs (variante vectorisée). |
| `Distances/NormalizedCosineDistanceWithVector.cs` | Cosinus pour vecteurs déjà normalisés. |
| `Distances/SquaredEuclideanDistanceWithVector.cs` | Distance euclidienne au carré. |
| `Distances/VectorDistanceHelpers.cs` | Fonctions utilitaires communes aux distances. |
| `Interfaces/IDistanceMetric.cs` | Contrat d'une métrique de distance. |
| `Interfaces/IHnswValueCodec.cs` | Contrat de sérialisation des valeurs. |
| `Interfaces/IVectorPreprocessor.cs` | Contrat de prétraitement des vecteurs. |
| `VectorPreprocessors/NoOpVectorPreprocessor.cs` | Préprocesseur sans effet. |
| `VectorPreprocessors/UnitLengthVectorPreprocessor.cs` | Normalise les vecteurs à longueur unitaire. |
