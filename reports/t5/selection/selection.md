# T5 — Sélection du modèle final

## Critères (déclarés avant les résultats)

1. Éligibilité : latence p95 CPU (1 échantillon, 1 thread) et taille du modèle sous les seuils.
2. Performance : AUC-PR de la validation croisée par saison (données de développement uniquement).
3. Égalité (écart ≤ seuil) : robustesse sur la validation, puis complexité (nombre de paramètres).

## Tableau

| variant        |   cv_auprc |   val_auprc |   robustesse_val |   latence_p50_ms_1thread |   latence_p95_ms_1thread |   taille_mo |   n_parametres | eligible   |   test_auprc |
|:---------------|-----------:|------------:|-----------------:|-------------------------:|-------------------------:|------------:|---------------:|:-----------|-------------:|
| Image seule    |      0.499 |       0.752 |            0.728 |                    3.059 |                    3.543 |       0.422 |         108033 | True       |        0.523 |
| Météo seule    |      0.563 |       0.802 |            0.745 |                    0.902 |                    1.082 |       0.079 |          19681 | True       |        0.548 |
| Fusion tardive |      0.744 |       0.859 |            0.81  |                    4.15  |                    7.919 |       0.497 |         126658 | True       |        0.796 |
| Concaténation  |      0.781 |       0.891 |            0.837 |                    4.276 |                    5.086 |       0.533 |         136035 | True       |        0.789 |
| GMU            |      0.767 |       0.88  |            0.825 |                    4.049 |                    4.892 |       0.518 |         131940 | True       |        0.742 |

(`test_auprc` est rapporté pour information : il n'intervient pas dans la règle.)

## Décision

- Éligibles (latence p95 ≤ 50 ms, taille ≤ 5 Mo) : Image seule, Météo seule, Fusion tardive, Concaténation, GMU.
- Meilleure AUC-PR (validation croisée) : 0.781 ; à égalité (écart ≤ 0.02) : Concaténation, GMU.
- Départage par la robustesse (validation) puis la taille : **Concaténation**.
- Graine déployée : 42 (meilleure AUC-PR de validation), seuil 0.954, température 2.11.

## Compression (bonus) : quantification dynamique int8 (couches linéaires et GRU)

|                |   taille_mo |   p50_ms |   p95_ms |   val_auprc |   test_auprc |
|:---------------|------------:|---------:|---------:|------------:|-------------:|
| float32        |      0.5333 |   3.9955 |   4.8536 |      0.9063 |       0.8285 |
| int8 dynamique |      0.4254 |   4.728  |   6.7584 |      0.8971 |       0.8242 |

## Registre MLflow

{'name': 'projet7-stress-hydrique', 'version': '1', 'alias': 'champion', 'run_id': '639f3d74eef446de99dbbf91eea64c28'}

