# HNSW avec Write-Ahead Log (WAL)

Utilisation d'un Write-Ahead Log (WAL) combiné à un index HNSW (Hierarchical Navigable Small World) dans les bases de données vectorielles (comme Qdrant, Milvus, Weaviate ou pgvector).

- 1 Pourquoi associer HNSW et Write-Ahead Log (WAL) ?

L'algorithme HNSW est une structure de graphe multi-couches très rapide pour la recherche de similarité vectorielle, mais il vit principalement en mémoire vive (RAM) et est coûteux à reconstruire ou à écrire sur disque à chaque modification.
Le Write-Ahead Log (WAL) résout le problème de la persistance et de la fiabilité :
- Garantie de durabilité. Avant qu'un nouveau vecteur ne soit inséré, mis à jour ou supprimé dans le graphe HNSW en mémoire, l'opération est d'abord écrite séquentiellement dans un fichier journal (le WAL) sur le disque.
- Rapidité d'écriture. Écrire à la fin d'un fichier séquentiel (append-only) est beaucoup plus rapide que de sauvegarder l'intégralité du graphe HNSW à chaque insertion.
- Reprise après incident (Crash Recovery). Si le serveur plante ou redémarre avant que l'index HNSW en mémoire n'ait été sauvegardé sur le disque (via un snapshot), la base de données relit le WAL au démarrage pour rejouer les opérations manquantes et reconstruire l'état exact du graphe.

- 2 Comment fonctionne le flux d'écriture ?

- Réception : Une requête d'insertion d'un vecteur arrive.
- Écriture WAL : La mutation est enregistrée sur le disque dans le journal WAL.
- Mise à jour HNSW : Le vecteur est inséré dans le graphe HNSW en mémoire (recherche des plus proches voisins et création des liens bidirectionnels sur les différentes couches).
- Confirmation : La base confirme au client que l'écriture est validée.
- Checkpoints / Snapshots : Périodiquement, l'état complet de l'index HNSW est écrit sur le disque (snapshot), ce qui permet de purger les anciennes entrées du WAL.