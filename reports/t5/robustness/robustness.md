# T5 — Robustesse (test 2024-25, moyenne sur 5 graines)

## Modalité manquante et corruptions

|                                |   image_only |   meteo_only |   late |   concat |   gmu |
|:-------------------------------|-------------:|-------------:|-------:|---------:|------:|
| ('image_blur', 0.0)            |        0.523 |        0.548 |  0.796 |    0.789 | 0.742 |
| ('image_blur', 1.0)            |        0.491 |        0.548 |  0.772 |    0.773 | 0.712 |
| ('image_blur', 2.0)            |        0.453 |        0.548 |  0.761 |    0.765 | 0.685 |
| ('image_blur', 3.0)            |        0.442 |        0.548 |  0.755 |    0.756 | 0.664 |
| ('image_blur', 4.0)            |        0.434 |        0.548 |  0.752 |    0.748 | 0.65  |
| ('image_gaussian_noise', 0.0)  |        0.523 |        0.548 |  0.796 |    0.789 | 0.742 |
| ('image_gaussian_noise', 0.25) |        0.559 |        0.548 |  0.808 |    0.798 | 0.773 |
| ('image_gaussian_noise', 0.5)  |        0.572 |        0.548 |  0.819 |    0.82  | 0.794 |
| ('image_gaussian_noise', 1.0)  |        0.601 |        0.548 |  0.791 |    0.844 | 0.785 |
| ('image_gaussian_noise', 2.0)  |        0.607 |        0.548 |  0.631 |    0.846 | 0.799 |
| ('image_occlusion', 0.0)       |        0.523 |        0.548 |  0.796 |    0.789 | 0.742 |
| ('image_occlusion', 0.1)       |        0.559 |        0.548 |  0.771 |    0.763 | 0.78  |
| ('image_occlusion', 0.25)      |        0.584 |        0.548 |  0.73  |    0.72  | 0.796 |
| ('image_occlusion', 0.5)       |        0.61  |        0.548 |  0.645 |    0.676 | 0.805 |
| ('image_occlusion', 0.75)      |        0.601 |        0.548 |  0.498 |    0.474 | 0.776 |
| ('manquante_image', 0.0)       |        0.523 |        0.548 |  0.796 |    0.789 | 0.742 |
| ('manquante_image', 0.25)      |        0.461 |        0.548 |  0.516 |    0.649 | 0.604 |
| ('manquante_image', 0.5)       |        0.384 |        0.548 |  0.389 |    0.533 | 0.536 |
| ('manquante_image', 1.0)       |        0.119 |        0.548 |  0.319 |    0.252 | 0.469 |
| ('manquante_meteo', 0.0)       |        0.523 |        0.548 |  0.796 |    0.789 | 0.742 |
| ('manquante_meteo', 0.25)      |        0.523 |        0.427 |  0.642 |    0.62  | 0.589 |
| ('manquante_meteo', 0.5)       |        0.523 |        0.344 |  0.607 |    0.593 | 0.545 |
| ('manquante_meteo', 1.0)       |        0.523 |        0.119 |  0.531 |    0.532 | 0.487 |
| ('meteo_gaussian_noise', 0.0)  |        0.523 |        0.548 |  0.796 |    0.789 | 0.742 |
| ('meteo_gaussian_noise', 0.25) |        0.523 |        0.524 |  0.768 |    0.775 | 0.707 |
| ('meteo_gaussian_noise', 0.5)  |        0.523 |        0.501 |  0.734 |    0.74  | 0.67  |
| ('meteo_gaussian_noise', 1.0)  |        0.523 |        0.438 |  0.666 |    0.681 | 0.6   |
| ('meteo_gaussian_noise', 2.0)  |        0.523 |        0.385 |  0.588 |    0.577 | 0.514 |
| ('meteo_outliers', 0.0)        |        0.523 |        0.548 |  0.796 |    0.789 | 0.742 |
| ('meteo_outliers', 0.05)       |        0.523 |        0.437 |  0.683 |    0.675 | 0.607 |
| ('meteo_outliers', 0.1)        |        0.523 |        0.393 |  0.614 |    0.603 | 0.537 |
| ('meteo_outliers', 0.2)        |        0.523 |        0.341 |  0.557 |    0.537 | 0.47  |
| ('meteo_outliers', 0.3)        |        0.523 |        0.311 |  0.51  |    0.501 | 0.419 |
| ('meteo_truncation', 0.0)      |        0.523 |        0.548 |  0.796 |    0.789 | 0.742 |
| ('meteo_truncation', 5.0)      |        0.523 |        0.462 |  0.71  |    0.684 | 0.618 |
| ('meteo_truncation', 10.0)     |        0.523 |        0.462 |  0.739 |    0.658 | 0.652 |
| ('meteo_truncation', 20.0)     |        0.523 |        0.524 |  0.561 |    0.556 | 0.559 |
| ('meteo_truncation', 25.0)     |        0.523 |        0.753 |  0.761 |    0.73  | 0.778 |

## Score de robustesse (conditions d'intensité moyenne + 50 % de modalité absente)

| Modèle | Test propre | Score robustesse test | Score robustesse validation |
|---|---|---|---|
| Image seule | 0.523 | 0.510 | 0.728 |
| Météo seule | 0.548 | 0.486 | 0.745 |
| Fusion tardive | 0.796 | 0.674 | 0.810 |
| Concaténation | 0.789 | 0.679 | 0.837 |
| GMU | 0.742 | 0.652 | 0.825 |

## Incohérence entre modalités (météo d'un autre échantillon)

| variant    |   auprc_label_image |   auprc_label_meteo |   suit_meteo_% |   suit_image_% |   entropie_coherent |   entropie_incoherent |   porte_coherent |   porte_incoherent |
|:-----------|--------------------:|--------------------:|---------------:|---------------:|--------------------:|----------------------:|-----------------:|-------------------:|
| image_only |               0.523 |               0.141 |         23.904 |         76.096 |               0.298 |                 0.298 |          nan     |            nan     |
| meteo_only |               0.142 |               0.548 |         58.095 |         41.905 |               0.2   |                 0.2   |          nan     |            nan     |
| late       |               0.308 |               0.275 |         47.791 |         52.209 |               0.508 |                 0.508 |          nan     |            nan     |
| concat     |               0.295 |               0.219 |         46.186 |         53.814 |               0.144 |                 0.12  |          nan     |            nan     |
| gmu        |               0.244 |               0.255 |         46.051 |         53.949 |               0.184 |                 0.183 |            0.445 |              0.459 |

`suit_meteo_%` / `suit_image_%` : parmi les paires dont les deux labels diffèrent, part des prédictions égales au label de la météo / de l'image. Entropie : incertitude moyenne des prédictions.

## Décalage temporel : validation croisée par saison (AUC-PR sur la saison retenue)

| fold      |   concat |   gmu |   image_only |   late |   meteo_only |   prévalence |
|:----------|---------:|------:|-------------:|-------:|-------------:|-------------:|
| 2019-2020 |    0.719 | 0.815 |        0.378 |  0.659 |        0.373 |        0.136 |
| 2020-2021 |    0.72  | 0.676 |        0.61  |  0.685 |        0.599 |        0.177 |
| 2021-2022 |    0.762 | 0.615 |        0.213 |  0.66  |        0.356 |        0.117 |
| 2022-2023 |    0.846 | 0.872 |        0.645 |  0.85  |        0.69  |        0.402 |
| 2023-2024 |    0.855 | 0.855 |        0.648 |  0.865 |        0.798 |        0.252 |

## Décalage géographique : entraîné sur une région, testé sur le test des deux régions

|                               | source_auprc   | cible_auprc   | prévalence source / cible   |
|:------------------------------|:---------------|:--------------|:----------------------------|
| ('de_beja', 'gmu')            | 0.285 ± 0.112  | 0.960 ± 0.012 | 0.057 / 0.188               |
| ('de_beja', 'image_only')     | 0.110 ± 0.019  | 0.554 ± 0.113 | 0.057 / 0.188               |
| ('de_beja', 'meteo_only')     | 0.343 ± 0.128  | 0.814 ± 0.071 | 0.057 / 0.188               |
| ('de_jendouba', 'gmu')        | 0.583 ± 0.070  | 0.130 ± 0.033 | 0.188 / 0.057               |
| ('de_jendouba', 'image_only') | 0.783 ± 0.039  | 0.138 ± 0.018 | 0.188 / 0.057               |
| ('de_jendouba', 'meteo_only') | 0.699 ± 0.260  | 0.189 ± 0.123 | 0.188 / 0.057               |
