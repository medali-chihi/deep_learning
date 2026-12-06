# Résultats sur le test (saison 2024-25) — moyenne ± écart-type sur 3 graines

134 échantillons, 11.9 % de stress (AUC-PR d'un classifieur aléatoire = 0.119). Seuil de décision choisi sur la validation.

| Modèle | Modalités | AUC-PR (principale) | F1 stress | Rappel stress | ROC-AUC | Nb paramètres | Temps / époque |
|---|---|---|---|---|---|---|---|
| image_only (unimodal-image) | image | 0.365 ± 0.030 | 0.456 ± 0.021 | 0.542 ± 0.036 | 0.870 ± 0.013 | 105 921 | 3.7 s |
| meteo_only (unimodal-meteo) | meteo | 0.736 ± 0.036 | 0.480 ± 0.223 | 0.333 ± 0.180 | 0.890 ± 0.012 | 20 737 | 1.0 s |
| late (fusion-simple-tardive) | image + meteo | 0.533 ± 0.123 | 0.205 ± 0.355 | 0.250 ± 0.433 | 0.892 ± 0.010 | 126 658 | 1.8 s |
| concat (fusion-simple-concat) | image + meteo | 0.632 ± 0.087 | 0.039 ± 0.068 | 0.021 ± 0.036 | 0.931 ± 0.017 | 132 931 | 4.3 s |
| gmu (fusion-retenue) | image + meteo | 0.663 ± 0.148 | 0.334 ± 0.290 | 0.250 ± 0.217 | 0.932 ± 0.024 | 141 123 | 5.3 s |

## Modalité masquée au test (AUC-PR)

| Modèle | Complet | Sans image | Sans météo |
|---|---|---|---|
| late | 0.533 ± 0.123 | 0.364 ± 0.298 | 0.401 ± 0.031 |
| concat | 0.632 ± 0.087 | 0.207 ± 0.021 | 0.447 ± 0.014 |
| gmu | 0.663 ± 0.148 | 0.208 ± 0.036 | 0.328 ± 0.015 |

## Porte GMU sur le test (part moyenne de l'image, z)

Stress : 0.333 · non-stress : 0.512 · global : 0.491
