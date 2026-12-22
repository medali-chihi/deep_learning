# T6 — Scénario de dérive (partie D.3)

- Flux : 12 périodes × 40 requêtes (saison 2024-25), image assombrie à partir de P04 ; étiquettes reçues avec 1 période(s) de retard.
- Modèle servi : projet7-stress-hydrique:4 (chargé depuis le registre MLflow).
- Première alerte : {'image': 'P05', 'meteo': 'P05', 'predictions': 'P01', 'manque_image': None, 'performance': None}

| periode   |   facteur_luminosite |   n |   mmd2_image |   p_image |   luminosite_delta |   ks_meteo_max |   psi_predictions |   taux_stress |   rappel |   precision |   auprc | alerte_image   | alerte_meteo   | alerte_predictions   | alerte_performance   |
|:----------|---------------------:|----:|-------------:|----------:|-------------------:|---------------:|------------------:|--------------:|---------:|------------:|--------:|:---------------|:---------------|:---------------------|:---------------------|
| P00       |                 1    |  40 |       0.0012 |    0.3234 |            -0.0045 |         0.4074 |            1.7174 |         0.1   |   0.6    |      0.75   |  0.7818 | False          | False          | False                | False                |
| P01       |                 1    |  40 |       0.0463 |    0.0199 |            -0.0889 |         0.4324 |            1.6838 |         0.2   |   0.75   |      0.75   |  0.8527 | False          | False          | True                 | False                |
| P02       |                 1    |  40 |       0.0998 |    0.01   |             0.1139 |         0.3895 |            2.8625 |         0.175 |   0.7895 |      0.7895 |  0.8738 | False          | False          | True                 | False                |
| P03       |                 1    |  40 |       0.0457 |    0.0299 |            -0.1159 |         0.3824 |            1.95   |         0.075 |   0.7778 |      0.7778 |  0.8557 | False          | False          | True                 | False                |
| P04       |                 0.92 |  40 |       0.0975 |    0.005  |            -0.0949 |         0.5324 |            2.5657 |         0.1   |   0.8    |      0.8571 |  0.8643 | False          | False          | True                 | False                |
| P05       |                 0.84 |  40 |       0.0486 |    0.0199 |            -0.3082 |         0.5116 |            1.8492 |         0.125 |   0.625  |      0.8333 |  0.7258 | True           | True           | True                 | False                |
| P06       |                 0.76 |  40 |       0.1882 |    0.005  |            -0.527  |         0.3574 |            2.7586 |         0.075 |   0.7333 |      0.9167 |  0.8016 | True           | False          | True                 | False                |
| P07       |                 0.68 |  40 |       0.0622 |    0.0149 |            -0.7828 |         0.4445 |            3.6011 |         0.075 |   0.6667 |      0.9091 |  0.7546 | True           | False          | True                 | False                |
| P08       |                 0.6  |  40 |       0.2807 |    0.005  |            -0.8913 |         0.3866 |            3.0265 |         0.025 |   0.875  |      1      |  0.8983 | True           | False          | True                 | False                |
| P09       |                 0.52 |  40 |       0.1165 |    0.005  |            -1.0739 |         0.3866 |            2.0038 |         0.15  |   0.9091 |      1      |  0.9308 | True           | False          | True                 | False                |
| P10       |                 0.44 |  40 |       0.2322 |    0.005  |            -1.2561 |         0.3658 |            1.937  |         0.075 |   1      |      1      |  1      | True           | False          | True                 | False                |
| P11       |                 0.4  |  40 |       0.1481 |    0.005  |            -1.3432 |         0.3324 |            2.0306 |         0.075 |   0.8571 |      1      |  0.9116 | True           | False          | True                 | False                |
