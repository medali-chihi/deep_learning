# T5 — Explicabilité

## E.1 Contribution des modalités (Shapley exact, logit de stress, test, 5 graines)

| variant   |   |φ image| |   |φ météo| |   |interaction| |   part météo % |   φ image (stress) |   φ météo (stress) |   φ image (non-stress) |   φ météo (non-stress) |   part météo % (erreurs) |
|:----------|------------:|------------:|----------------:|---------------:|-------------------:|-------------------:|-----------------------:|-----------------------:|-------------------------:|
| concat    |       2.594 |       4.508 |           0.712 |         63.474 |              2.18  |             -1.758 |                 -1.766 |                 -4.446 |                   53.727 |
| gmu       |       1.595 |       2.478 |           1.745 |         60.839 |              0.717 |             -1.037 |                 -1.245 |                 -2.328 |                   68.557 |
| late      |       1.147 |       1.748 |           2.155 |         60.381 |              0.568 |             -0.227 |                 -0.088 |                 -1.284 |                   59.379 |

## E.1 Interactions : projection EMAP (Hessel et Lee, 2020)

| variant   | auprc_modele   | auprc_emap    | r2_additif    |
|:----------|:---------------|:--------------|:--------------|
| concat    | 0.789 ± 0.056  | 0.746 ± 0.129 | 0.981 ± 0.013 |
| gmu       | 0.742 ± 0.058  | 0.553 ± 0.211 | 0.647 ± 0.103 |
| late      | 0.796 ± 0.101  | 0.821 ± 0.072 | 0.963 ± 0.021 |

`r2_additif` : part de la variance des logits f(image i, météo j) expliquée par une somme de deux fonctions (une par modalité). Proche de 1 et AUC-PR EMAP ≈ AUC-PR du modèle : pas d'interaction utile.


## E.2 Importance à l'intérieur des modalités (gmu, graine 42)

| Canal image | |IG| moyen |
|---|---|
| swir22 | 0.6091 |
| rededge3 | 0.3794 |
| nir | 0.3277 |
| rededge1 | 0.3066 |
| rededge2 | 0.2871 |
| ndvi | 0.1783 |
| blue | 0.1712 |
| green | 0.1584 |
| red | 0.1416 |

| Variable météo | |IG| moyen |
|---|---|
| PRECTOTCORR | 2.2799 |
| RH2M | 1.2885 |
| T2M_MIN | 1.2620 |
| WS2M | 1.1217 |
| GWETTOP | 0.7571 |
| T2M_MAX | 0.5639 |
| ALLSKY_SFC_SW_DWN | 0.4060 |
| GWETROOT | 0.3523 |
| T2M | 0.3366 |

| Permutation (baisse d'AUC-PR) | moyenne | é.-t. |
|---|---|---|
| image:swir22 | +0.4634 | 0.1221 |
| meteo:PRECTOTCORR | +0.4576 | 0.0787 |
| meteo:GWETTOP | +0.3731 | 0.0423 |
| meteo:RH2M | +0.1841 | 0.0749 |
| meteo:T2M_MIN | +0.1749 | 0.0933 |
| image:rededge1 | +0.1485 | 0.0501 |
| meteo:ALLSKY_SFC_SW_DWN | +0.1105 | 0.0568 |
| meteo:GWETROOT | +0.1009 | 0.0485 |
| meteo:WS2M | +0.0445 | 0.0870 |
| meteo:T2M_MAX | +0.0432 | 0.0387 |
| image:ndvi | +0.0391 | 0.0258 |
| image:green | +0.0282 | 0.0182 |
| image:blue | +0.0245 | 0.0196 |
| meteo:T2M | +0.0236 | 0.0310 |
| image:rededge3 | +0.0102 | 0.0069 |
| image:nir | +0.0089 | 0.0142 |
| image:rededge2 | +0.0077 | 0.0059 |
| image:red | +0.0061 | 0.0044 |

## E.3 Fidélité (aire sous la courbe ; suppression : plus bas = plus fidèle, insertion : plus haut)

|                        |   insertion |   suppression |
|:-----------------------|------------:|--------------:|
| ('image', 'Grad-CAM')  |       0.852 |         0.864 |
| ('image', 'IG')        |       0.908 |         0.859 |
| ('image', 'aléatoire') |       0.887 |         0.887 |
| ('image', 'occlusion') |       0.853 |         0.888 |
| ('meteo', 'IG')        |       0.934 |         0.831 |
| ('meteo', 'aléatoire') |       0.906 |         0.914 |
| ('meteo', 'occlusion') |       0.895 |         0.884 |

## E.3 Cohérence : randomisation en cascade (Spearman avec le modèle entraîné)

| couche_randomisee_jusqua   |   IG image |   Grad-CAM |   IG météo |
|:---------------------------|-----------:|-----------:|-----------:|
| head                       |      0.635 |      0.392 |      0.787 |
| fusion                     |      0.684 |      0.171 |      0.814 |
| aux                        |      0.684 |      0.171 |      0.814 |
| encoders.meteo             |      0.758 |      0.362 |      0.218 |
| encoders.image.proj        |      0.585 |      0.364 |      0.266 |
| encoders.image.b3          |      0.529 |      0.126 |      0.231 |
| encoders.image.b2          |      0.526 |      0.05  |      0.242 |
| encoders.image.b1          |      0.519 |     -0.046 |      0.238 |

## Galerie

| type   | sample_id              |   y |     p |   gate_image |   phi_image |   phi_meteo |   interaction |   pluie_30j_mm |   ndmi |   seuil_ndmi |   ndvi |
|:-------|:-----------------------|----:|------:|-------------:|------------:|------------:|--------------:|---------------:|-------:|-------------:|-------:|
| VP     | jendouba_05_2024-12-03 |   1 | 0.965 |        0.57  |       1.758 |       1.313 |        -1.585 |          30.94 | -0.168 |       -0.101 |  0.259 |
| VP     | jendouba_06_2024-12-03 |   1 | 0.964 |        0.557 |       1.73  |       1.327 |        -1.558 |          30.94 | -0.172 |       -0.101 |  0.271 |
| VN     | jendouba_03_2025-05-14 |   0 | 0.006 |        0.053 |      -1.616 |      -3.786 |         3.342 |         160.8  |  0.03  |       -0.006 |  0.398 |
| VN     | jendouba_01_2025-02-06 |   0 | 0.006 |        0.027 |      -0.142 |      -5.23  |         0.458 |         159.7  | -0.058 |        0.144 |  0.35  |
| FN     | beja_01_2024-12-13     |   1 | 0.007 |        0.051 |       0.84  |      -5.964 |        -1.197 |          47.55 | -0.205 |       -0.101 |  0.305 |
| FN     | beja_02_2025-04-12     |   1 | 0.008 |        0.114 |      -0.963 |      -4.134 |         2.394 |          48.76 |  0.22  |        0.238 |  0.554 |
