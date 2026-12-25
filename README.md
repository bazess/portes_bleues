# Portes bleues

[Code complet du projet LoRA](projet_lora/README.md) avec les scripts d’entraînement, d’inférence et de vérification de la mémorisation, les notebooks Colab, les configurations et les dépendances.

Projet de génération d’images de portes bleues marocaines avec Stable Diffusion 1.5 et LoRA. Le jeu de données comprend 30 photos recadrées en 512 × 512 pixels, dont 24 pour l’entraînement et 6 réservées au test.

- [Inventaire des photos](outputs/portes_bleues/inventaire_portes_bleues.xlsx) avec les légendes, les liens sources et les crédits disponibles.
- [Images de référence](outputs/baseline_portes_bleues.zip) avec les prompts et les paramètres de génération.
- [Comparaison de quatre modèles](outputs/comparaison_4_modeles.zip) pour les trois prompts de référence.

Les photos sources et les archives d’entraînement sont conservées localement. Certains crédits et certaines licences restent à vérifier dans l’inventaire.

Le script de comparaison utilise PyTorch avec CUDA, Diffusers, PEFT et Pillow. Il charge un fichier de poids LoRA au format Safetensors et reprend les paramètres de la baseline.

```sh
python compare_lora.py /path/to/pytorch_lora_weights.safetensors
```
