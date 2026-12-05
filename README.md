# Projet 7 — Surveillance agricole par télédétection (stress hydrique du blé)

Classification binaire du **stress hydrique** (0/1) sur des parcelles céréalières du nord-ouest tunisien
(Béja / Jendouba), saisons novembre → mai, du 2019-11-01 au 2025-05-31.

Un échantillon = **patch Sentinel-2 64×64 px (10 m)** d'un site à la date *t*
\+ **série météo / humidité du sol des 30 jours avant *t*** (NASA POWER) + **label**.

Sources (toutes accessibles sans compte) : Sentinel-2 L2A (Element84 Earth Search, STAC),
NASA POWER (API journalière), ESA WorldCover 2021 (sélection des sites cropland).
Détails, licences et biais : [data/DATA_CARD.md](data/DATA_CARD.md).

## Installation

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/macOS : source venv/bin/activate)
pip install -r requirements.txt
```

Python 3.9+. Toutes les commandes se lancent **depuis la racine du projet**.

## Pipeline de données

Tous les chemins, seuils et paramètres sont dans [configs/params.yaml](configs/params.yaml).

| # | Commande | Entrées → sorties |
|---|---|---|
| 1 | `python -m src.ingestion.sites --config configs/params.yaml` | WorldCover → `data/raw/sites.csv` (12 sites cropland) |
| 2 | `python -m src.ingestion.meteo --config configs/params.yaml` | NASA POWER → `data/raw/meteo/` |
| 3 | `python -m src.ingestion.sentinel2 --config configs/params.yaml` | Earth Search → `data/raw/sentinel2/` (patchs .npz + `index.csv`) |
| 4 | `python -m src.validation.checks --config configs/params.yaml --stage raw` | contrôles qualité des données brutes (arrêt si échec critique) |
| 5 | `python -m src.preprocessing.meteo --config configs/params.yaml` | → `data/interim/meteo.csv` |
| 6 | `python -m src.preprocessing.sentinel2 --config configs/params.yaml` | → `data/interim/sentinel2/` (réflectance, NDVI, NDMI, masque) |
| 7 | `python -m src.alignment.build_samples --config configs/params.yaml` | → `data/processed/samples/`, `index.csv`, `label_params.json` |
| 8 | `python -m src.splitting.split --config configs/params.yaml` | → `data/processed/splits/{train,val,test}.csv`, `norm_stats.json` |
| 9 | `python -m src.validation.checks --config configs/params.yaml --stage processed` | cohérence inter-modalités, anti-fuite |
| 10 | `python -m src.reporting.stats --config configs/params.yaml` | → `data/processed/reports/stats.md` / `.json` |

Test rapide de la collecte Sentinel-2 : `python -m src.ingestion.sentinel2 --config configs/params.yaml --limit 3`
(3 patchs gardés par site). Les patchs déjà téléchargés sont réutilisés (cache sur l'identifiant de scène et
la position du site), donc relancer une étape ne re-télécharge rien.

## Choix importants

- **Réflectance = DN × 1e-4, sans offset.** Les métadonnées STAC annoncent un offset de -0.1 (baseline ≥ 04.00),
  mais un test sur des pixels d'eau montre que les COG Earth Search ne contiennent pas cet offset
  (détails dans `configs/params.yaml` et `src/ingestion/sentinel2.py`).
- **Label** : stress = 1 si NDMI moyen du patch (pixels clairs) < seuil **et** pluie sur 30 j < 20 mm.
  Seuil NDMI = 30ᵉ percentile calculé **sur les saisons de train uniquement**.
- **Anti-fuite** : `nir08` et `swir16` (qui définissent le NDMI) sont **retirées de l'entrée image** ;
  la fenêtre météo est **[t-30, t-1]** ; découpage **par saison agricole**
  (train 2019-2023, val 2023-24, test 2024-25) ; normalisation estimée sur le train seulement.

## Structure

```
configs/params.yaml        paramètres (chemins, période, sites, seuils)
src/common.py              config, journal, sites, saisons
src/ingestion/             sites.py (WorldCover), meteo.py (NASA POWER), sentinel2.py (STAC + COG)
src/validation/            checks.py : contrôles qualité raw / processed
src/preprocessing/         meteo.py, sentinel2.py
src/alignment/             build_samples.py : fenêtre météo + label + tenseurs
src/splitting/             split.py : train/val/test par saison + stats de normalisation
src/reporting/             stats.py : rapport de statistiques
src/fusion/                (T3/T4) modèles de fusion
data/raw → data/interim → data/processed   (hors Git)
```

## Format d'un échantillon (`data/processed/samples/<site>_<date>.npz`)

| clé | forme | contenu |
|---|---|---|
| `image` | float32 [9, 64, 64] | blue, green, red, rededge1-3, nir, swir22 (réflectance) + NDVI |
| `valid` | bool [64, 64] | pixel clair (ni nuage ni no-data) |
| `meteo` | float32 [30, 9] | T2M, T2M_MAX, T2M_MIN, PRECTOTCORR, RH2M, ALLSKY_SFC_SW_DWN, WS2M, GWETTOP, GWETROOT |
| `label` | int64 | 0 / 1 |

Les données ne sont pas normalisées sur disque : appliquer `splits/norm_stats.json` au chargement.
