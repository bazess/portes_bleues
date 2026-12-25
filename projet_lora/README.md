# Portes bleues du Maroc avec LoRA

Projet 5 d’IA générative visuelle, EMSI Rabat, Mohamed Baaziz. Stable Diffusion 1.5 est adapté sur 24 images légendées. Sur trois prompts à graine fixe, la LoRA rang 8 / 500 étapes obtient 8/9, contre 6/9 pour le modèle de base. Les grilles sont disponibles dans [l’archive des comparaisons](../outputs/comparaison_4_modeles.zip).

## Reproduire dans Colab

Sélectionner Python 3 et un GPU T4. Mettre le dossier du projet sur Google Drive ou l’extraire dans Colab. Pour conserver les checkpoints entre deux sessions, indiquer un dossier Drive monté comme `--output`. La mémoire se relève toutes les secondes et le script reprend le dernier checkpoint complet présent dans ce dossier. La première exécution télécharge Stable Diffusion depuis Hugging Face.

Dans le dossier du projet, utiliser un environnement où PyTorch CUDA est actif et exécuter les commandes suivantes. Sur Colab, préfixer les commandes shell par `!` ou les mettre dans une cellule `%%bash`. Dans la session d’entraînement, supprimer `torchao` uniquement si PEFT signale une version incompatible. La configuration fp16 n’utilise pas ce module optionnel.

```bash
python -m pip install -r requirements.txt
python src/train.py --data /content/dataset_lora/train --output ./outputs
python src/inference.py --weights ./outputs
```

Les chemins d’exemple supposent que `dataset_lora_pret.zip` a été extrait dans `/content/dataset_lora` et contient le dossier `train/`. Pour relancer une seule configuration, ajouter `--run r8_500`, `--run r4_500` ou `--run r4_1000`. Un dossier qui contient déjà les poids finaux est réutilisé. Pour générer les grilles à partir des archives Colab existantes, placer les poids finaux dans `outputs/lora_r4_500/`, `outputs/lora_r8_500/` et `outputs/lora_r4_1000/`.

## Démonstration et rendu

- `notebooks/Demo_LoRA.ipynb` ouvre l’interface interactive dans Colab. Il demande l’archive `lora_essais_2_et_3.zip` si les poids de rang 8 manquent.
- Les données et les poids restent hors de Git. Voir `data/README.md` et `docs/SOURCES_ET_LIMITES.md`.

## Mettre en ligne

Créer un dépôt GitHub vide, puis exécuter depuis le dossier du projet. Utiliser une visibilité adaptée au rendu du cours et vérifier les licences des visuels avant de rendre le dépôt public.

```bash
git init -b main
git add .
git commit -m "Ajouter le projet LoRA sur les portes bleues"
git remote add origin URL_DU_DEPOT
git push -u origin main
```

Le dépôt doit refléter les contributions et les dates réelles. L’historique de Colab et les journaux peuvent documenter les étapes déjà effectuées.
