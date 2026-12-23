# Fiche modèle — Concaténation (projet 7, stress hydrique du blé)

Version : registre MLflow `projet7-stress-hydrique` v1 (alias `champion`), graine 42, tag Git `task5`, données = `dvc.lock` du même commit.

## Usage prévu

Signaler, pour une parcelle céréalière du nord-ouest tunisien (Béja, Jendouba), un risque de stress hydrique à une date de passage Sentinel-2 (saison novembre → mai), à partir du patch image 640 m × 640 m et des 30 jours de météo / humidité du sol qui précèdent. Outil d'aide à la surveillance et d'enseignement ; **non validé pour une décision agronomique** (le label est une règle, pas une mesure de terrain). Hors domaine : autres régions, autres cultures, été, images non Sentinel-2 L2A.

## Données

Sentinel-2 L2A (Earth Search), NASA POWER, ESA WorldCover (voir `data/DATA_CARD.md`). 720 échantillons (12 sites, 2019-2025) ; entraînement 2019-2023 (475), validation 2023-24 (111), test 2024-25 (134, 16 stress). Label : NDMI < 40ᵉ percentile du mois ET pluie 30 j < 50 mm.

## Modèle

Variante `concat` (image + meteo), 136 035 paramètres, 0.53 Mo, latence CPU 1 thread p50 4.3 ms / p95 5.1 ms. Hyperparamètres : recherche Optuna (voir `reports/t5/hpo/concat_best.json`). Seuil de décision 0.954 (choisi sur la validation) ; probabilités calibrées par une température 2.11.

## Performances (test 2024-25, jamais utilisé pour les choix)

| Mesure | Valeur |
|---|---|
| AUC-PR (5 graines) | 0.789 ± 0.056 (IC 95 % [0.636 ; 0.919], hasard 0.119) |
| ROC-AUC | 0.922 ± 0.014 |
| F1 / rappel / précision (stress) | 0.334 / 0.325 / 0.527 |
| ECE brute → après température | 0.060 → 0.088 |
| AUC-PR validation croisée par saison | 0.781 ± 0.085 |

**Par sous-groupe (graine déployée)**

| groupe            |   n |   n_stress |   auprc |   rappel_stress |   taux_fausses_alertes |
|:------------------|----:|-----------:|--------:|----------------:|-----------------------:|
| region = beja     |  70 |          4 |   0.137 |               0 |                      0 |
| region = jendouba |  64 |         12 |   1     |               0 |                      0 |
| mois = 1          |   7 |          0 | —  | —  |                      0 |
| mois = 2          |  16 |          0 | —  | —  |                      0 |
| mois = 3          |  32 |          0 | —  | —  |                      0 |
| mois = 4          |  18 |          1 |   0.2   |               0 |                      0 |
| mois = 5          |  22 |          0 | —  | —  |                      0 |
| mois = 11         |  23 |          9 |   1     |               0 |                      0 |
| mois = 12         |  16 |          6 |   0.758 |               0 |                      0 |

« — » : pas de cas de stress dans le sous-groupe, donc la métrique n'est pas définie. Le rappel est nul partout parce que le seuil choisi sur la validation (0,954) est trop strict pour la saison de test (voir partie F).

## Robustesse

Score de robustesse (50 % de modalité absente + corruptions moyennes) : test 0.679 (propre : 0.789). Détails : `reports/t5/robustness/robustness.md`.

## Limites, risques et biais

- Label construit (NDMI + pluie), sans vérité terrain ; la pluie entre dans le label, ce qui favorise la météo.
- Météo NASA POWER à maille ≈ 50 km : environ 4 séries distinctes pour 12 sites.
- Peu de données : 16 cas de stress au test ; les scores varient fortement d'une saison à l'autre (validation croisée), et d'une graine à l'autre.
- Images nuageuses (31 %) exclues à la collecte : le modèle n'a vu que des jours clairs.
- Risque d'usage : une fausse alerte peut entraîner une irrigation inutile, un stress manqué une perte de rendement ; garder un humain dans la boucle et surveiller la dérive des saisons (T6).
