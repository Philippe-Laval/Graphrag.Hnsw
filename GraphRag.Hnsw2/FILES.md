# GraphRag.Hnsw2 – Description des fichiers

Évolution de `GraphRag.Hnsw` : index HNSW en mémoire avec **persistance binaire** (sauvegarde/chargement) et codecs de valeurs.

## Fichiers

| Fichier | Description |
|---|---|
| `HnswIndex.cs` | Classe `HnswIndex<T>` : index HNSW thread-safe (ajout, recherche). |
| `HnswIndexSave.cs` | Partie de `HnswIndex<T>` dédiée à la sauvegarde/chargement. |
| `HnswOptions.cs` | Paramètres de l'index (M, EfConstruction, DefaultEfSearch, etc.). |
| `HnswSearchResult.cs` | Résultat d'une recherche (NodeId, Value, Distance). |
| `HnswLoadLimits.cs` | Limites de sécurité appliquées au chargement d'un fichier. |
| `HnswBinaryWriter.cs` | Écriture du format binaire. |
| `HnswBinaryReader.cs` | Lecture du format binaire. |
| `Crc32.cs` | Calcul de somme de contrôle CRC32 pour l'intégrité des données. |
| `Codecs/JsonValueCodec.cs` | Codec `IHnswValueCodec<T>` sérialisant les valeurs en JSON. |
| `Codecs/Utf8StringValueCodec.cs` | Codec pour valeurs `string` en UTF-8. |
| `Distances/CosineDistance.cs` | Distance cosinus. |
| `Distances/EuclideanDistance.cs` | Distance euclidienne. |
| `Interfaces/IDistanceMetric.cs` | Contrat d'une métrique de distance. |
| `Interfaces/IHnswValueCodec.cs` | Contrat de sérialisation des valeurs associées aux vecteurs. |
| `FILE_FORMAT.md` | Spécification du format de fichier. |
| `README.md` | Documentation générale. |
