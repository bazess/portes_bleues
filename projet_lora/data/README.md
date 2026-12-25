# Données

L’archive de travail préparée contient 24 images au format JPEG, 512 × 512 et un fichier `train/metadata.jsonl`. Chaque ligne contient `file_name` et `text`. Exemple de structure :

```json
{"file_name":"porte_01.jpg","text":"An open blue door in a white wall."}
```

La recherche des images a commencé dans [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Blue_doors_in_Morocco). L’archive préparée ne contient pas les attestations de licence par photo. Conserver l’inventaire d’origine en dehors du dossier d’entraînement et utiliser son attribution exacte avant toute redistribution. Six images avaient été réservées et ne figurent pas dans l’archive préparée. Aucun score de test indépendant n’a été calculé.
