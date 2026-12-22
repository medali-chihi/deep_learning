# T5 — Protocole d'évaluation (test 2024-25 : 134 échantillons, 16 stress, hasard AUC-PR = 0.119)

Graines : [42, 43, 44, 45, 46]. Seuil de décision choisi sur la validation. IC à 95 % : bootstrap stratifié (2000 rééchantillonnages du test) de la moyenne sur les graines.

## Performances

| Modèle | AUC-PR test (moy. ± é.-t.) | IC 95 % | ROC-AUC | F1 stress | Rappel stress | F1 non-stress | ECE brute | ECE (température) | AUC-PR validation | AUC-PR validation croisée |
|---|---|---|---|---|---|---|---|---|---|---|
| Image seule | 0.523 ± 0.068 | [0.371 ; 0.749] | 0.891 ± 0.012 | 0.543 ± 0.071 | 0.600 ± 0.114 | 0.930 ± 0.017 | 0.194 ± 0.048 | 0.196 ± 0.058 | 0.752 ± 0.050 | 0.499 ± 0.192 |
| Météo seule | 0.548 ± 0.204 | [0.404 ; 0.709] | 0.841 ± 0.063 | 0.241 ± 0.192 | 0.163 ± 0.163 | 0.944 ± 0.005 | 0.180 ± 0.015 | 0.151 ± 0.021 | 0.802 ± 0.013 | 0.563 ± 0.186 |
| Fusion tardive | 0.796 ± 0.101 | [0.635 ; 0.931] | 0.914 ± 0.021 | 0.273 ± 0.378 | 0.225 ± 0.321 | 0.949 ± 0.017 | 0.217 ± 0.065 | 0.168 ± 0.080 | 0.859 ± 0.033 | 0.744 ± 0.104 |
| Concaténation | 0.789 ± 0.056 | [0.636 ; 0.919] | 0.922 ± 0.014 | 0.334 ± 0.407 | 0.325 ± 0.423 | 0.950 ± 0.018 | 0.060 ± 0.014 | 0.088 ± 0.050 | 0.891 ± 0.011 | 0.781 ± 0.085 |
| GMU (retenue) | 0.742 ± 0.058 | [0.577 ; 0.885] | 0.904 ± 0.030 | 0.317 ± 0.258 | 0.275 ± 0.321 | 0.945 ± 0.007 | 0.079 ± 0.029 | 0.095 ± 0.028 | 0.880 ± 0.019 | 0.767 ± 0.114 |

## Matrices de confusion (test, somme des 5 graines)

| Modèle | VP | FN | FP | VN |
|---|---|---|---|---|
| Image seule | 48 | 32 | 49 | 541 |
| Météo seule | 13 | 67 | 3 | 587 |
| Fusion tardive | 18 | 62 | 2 | 588 |
| Concaténation | 26 | 54 | 8 | 582 |
| GMU (retenue) | 22 | 58 | 10 | 580 |

## Tests statistiques : GMU (retenue) contre les autres modèles

Meilleur unimodal (validation croisée) : **Météo seule** ; meilleure fusion simple : **Concaténation**.

| Comparé à | Δ AUC-PR test [IC 95 %] | p bootstrap | McNemar ensemble (b / c, p) | McNemar par graine (p) | Wilcoxon test, 5 graines (p) | Wilcoxon validation croisée, plis × graines (n, p) |
|---|---|---|---|---|---|---|
| Météo seule | +0.194 [+0.105 ; +0.286] | 0.000 | 0 / 0, p = 1.000 | 1.00, 1.00, 0.25, 1.00, 1.00 | 0.062 | n = 15, Δ méd. +0.139, p = 0.000 |
| Concaténation | -0.047 [-0.108 ; +0.026] | 0.226 | 0 / 4, p = 0.125 | 0.50, 1.00, 0.03, 0.50, 0.51 | 0.438 | n = 15, Δ méd. +0.001, p = 0.934 |
| Image seule | +0.219 [+0.001 ; +0.382] | 0.049 | 10 / 7, p = 0.629 | 1.00, 0.65, 1.00, 1.00, 0.12 | 0.062 | n = 15, Δ méd. +0.261, p = 0.000 |
| Fusion tardive | -0.054 [-0.119 ; +0.023] | 0.181 | 0 / 2, p = 0.500 | 0.50, 1.00, 0.50, 0.50, 0.15 | 0.438 | n = 15, Δ méd. -0.000, p = 0.524 |

b = la fusion a raison et l'autre modèle tort ; c = l'inverse. Avec 5 graines, le plus petit p possible d'un Wilcoxon bilatéral est 0,0625 : le test par plis × graines (15 paires) est le plus informatif.


## Analyse d'erreurs

Modèle analysé : **gmu** (ensemble des 5 graines, probabilité moyenne, seuil moyen 0.895) sur le test 2024-25. Comparaison : image seule, météo seule.

Erreurs : 14 faux négatifs (stress manqués) sur 16 stress, 0 faux positifs sur 118 non-stress.


**Par mois**

|   month |   n |   n_stress |   erreurs |   taux_erreur_% |
|--------:|----:|-----------:|----------:|----------------:|
|       1 |   7 |          0 |         0 |             0   |
|       2 |  16 |          0 |         0 |             0   |
|       3 |  32 |          0 |         0 |             0   |
|       4 |  18 |          1 |         1 |             5.6 |
|       5 |  22 |          0 |         0 |             0   |
|      11 |  23 |          9 |         9 |            39.1 |
|      12 |  16 |          6 |         4 |            25   |

**Par région**

| region   |   n |   n_stress |   erreurs |   taux_erreur_% |
|:---------|----:|-----------:|----------:|----------------:|
| beja     |  70 |          4 |         4 |             5.7 |
| jendouba |  64 |         12 |        10 |            15.6 |

**Patch nuageux (< 90 % clair)**

| nuageux   |   n |   n_stress |   erreurs |   taux_erreur_% |
|:----------|----:|-----------:|----------:|----------------:|
| False     | 125 |         15 |        13 |            10.4 |
| True      |   9 |          1 |         1 |            11.1 |

**Proche de la frontière du label (|marge NDMI| < 0,03 ou |marge pluie| < 10 mm)**

| proche_frontiere   |   n |   n_stress |   erreurs |   taux_erreur_% |
|:-------------------|----:|-----------:|----------:|----------------:|
| False              |  81 |          6 |         4 |             4.9 |
| True               |  53 |         10 |        10 |            18.9 |

**Désaccord entre image seule et météo seule**

| desaccord_unimodaux   |   n |   n_stress |   erreurs |   taux_erreur_% |
|:----------------------|----:|-----------:|----------:|----------------:|
| False                 | 117 |          9 |         7 |             6   |
| True                  |  17 |          7 |         7 |            41.2 |

**Liste des erreurs**

| sample_id              | erreur       | site_id     | date       |   label |   p_fusion |   p_image |   p_meteo |   gate_image |   marge_ndmi |   marge_pluie_mm |   valid_frac |
|:-----------------------|:-------------|:------------|:-----------|--------:|-----------:|----------:|----------:|-------------:|-------------:|-----------------:|-------------:|
| beja_02_2025-04-12     | faux négatif | beja_02     | 2025-04-12 |       1 |      0.035 |     0.079 |     0.152 |        0.223 |       -0.018 |            -1.24 |        0.996 |
| beja_01_2024-12-13     | faux négatif | beja_01     | 2024-12-13 |       1 |      0.038 |     0.602 |     0.003 |        0.058 |       -0.103 |            -2.45 |        1     |
| jendouba_04_2024-12-13 | faux négatif | jendouba_04 | 2024-12-13 |       1 |      0.261 |     0.849 |     0.344 |        0.231 |       -0.116 |            -3.64 |        1     |
| beja_02_2024-12-03     | faux négatif | beja_02     | 2024-12-03 |       1 |      0.375 |     0.695 |     0.267 |        0.26  |       -0.033 |           -17.28 |        0.854 |
| beja_01_2024-12-03     | faux négatif | beja_01     | 2024-12-03 |       1 |      0.397 |     0.701 |     0.267 |        0.323 |       -0.1   |           -17.28 |        0.998 |
| jendouba_05_2024-11-03 | faux négatif | jendouba_05 | 2024-11-03 |       1 |      0.452 |     0.831 |     0.5   |        0.26  |       -0.082 |            -8.25 |        1     |
| jendouba_02_2024-11-03 | faux négatif | jendouba_02 | 2024-11-03 |       1 |      0.458 |     0.861 |     0.5   |        0.26  |       -0.048 |            -8.25 |        1     |
| jendouba_03_2024-11-03 | faux négatif | jendouba_03 | 2024-11-03 |       1 |      0.461 |     0.883 |     0.5   |        0.255 |       -0.016 |            -8.25 |        1     |
| jendouba_04_2024-11-03 | faux négatif | jendouba_04 | 2024-11-03 |       1 |      0.461 |     0.874 |     0.5   |        0.257 |       -0.05  |            -8.25 |        1     |
| jendouba_01_2024-11-23 | faux négatif | jendouba_01 | 2024-11-23 |       1 |      0.477 |     0.882 |     0.743 |        0.275 |       -0.051 |           -17.99 |        1     |
| jendouba_02_2024-11-23 | faux négatif | jendouba_02 | 2024-11-23 |       1 |      0.478 |     0.77  |     0.743 |        0.273 |       -0.031 |           -17.99 |        1     |
| jendouba_03_2024-11-08 | faux négatif | jendouba_03 | 2024-11-08 |       1 |      0.626 |     0.896 |     0.728 |        0.267 |       -0.025 |            -3.65 |        1     |
| jendouba_06_2024-11-08 | faux négatif | jendouba_06 | 2024-11-08 |       1 |      0.627 |     0.733 |     0.728 |        0.262 |       -0.014 |            -3.65 |        1     |
| jendouba_05_2024-11-08 | faux négatif | jendouba_05 | 2024-11-08 |       1 |      0.627 |     0.74  |     0.728 |        0.265 |       -0.066 |            -3.65 |        1     |
