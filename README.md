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

Outils DataOps (DVC, tests, lint) : `pip install -r requirements-dev.txt`.
PyTorch CPU : `pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`.

## Pipeline en une commande

```bash
dvc repro          # reconstruit tout depuis les sources ; ne relance que les étapes impactées
dvc dag            # affiche le graphe des 10 étapes
pytest -q          # tests unitaires + tests de qualité des données
```

Le pipeline est déclaré dans [dvc.yaml](dvc.yaml). Il s'arrête si un contrôle qualité critique échoue
(étapes `validate_raw` et `validate_processed`).

## Entraînement et évaluation des modèles (T4)

`dvc repro` entraîne aussi les 5 variantes × 3 graines (étapes `train@<variante>-<graine>`) puis évalue
chaque modèle **une seule fois** sur le test (étape `evaluate`). Tout est piloté par `configs/params.yaml`
(sections `model`, `train`, `augment`, `mlflow`).

| Variante | Modalités | Fusion | Tag MLflow |
|---|---|---|---|
| `image_only` | image | aucune | unimodal-image |
| `meteo_only` | météo | aucune | unimodal-meteo |
| `late` | image + météo | tardive (moyenne des probabilités) | fusion-simple-tardive |
| `concat` | image + météo | concaténation | fusion-simple-concat |
| `gmu` | image + météo | GMU (retenue en T3) | fusion-retenue |

```bash
dvc repro train@gmu-42                     # un seul run
python -m src.train --variant gmu --seed 42 # idem, hors DVC
dvc exp run -S train.lr=0.0005             # expérience DVC avec un paramètre modifié
dvc metrics show                           # métriques de test (reports/metrics.json)
dvc plots show                             # courbes d'apprentissage (reports/plots/)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # interface MLflow : http://127.0.0.1:5000
```

Chaque run MLflow (expérience `projet7-stress-hydrique`) contient : la configuration complète, le commit Git,
l'empreinte de `dvc.lock` et des splits, les courbes par époque (pertes, AUC-PR de validation, temps, mémoire),
les métriques de test, la matrice de confusion, le meilleur point de contrôle et les courbes en image.
Le tableau comparatif est généré dans [reports/results.md](reports/results.md).

## Démo interactive

```bash
streamlit run app/demo.py          # ouvre http://localhost:8501
```

Interface de présentation de tout le projet, en langage simple, en lecture seule des sorties du pipeline
(données préparées, modèles, rapports, base MLflow, Git, `dvc.yaml`/`dvc.lock`). Code : [app/](app/)
(`demo.py` = navigation, `core.py` = chargements mis en cache, `views/` = une page par fichier).

| Page | Contenu |
|---|---|
| Accueil | le projet en 4 étapes, chiffres clés, message principal |
| Lexique des termes | NDVI, NDMI, AUC-PR, GMU, DVC, MLflow… expliqués simplement (recherche) |
| Données collectées (T2) | carte des 12 parcelles, images gardées / écartées, règle du label, découpage, contrôles qualité, fiche de données |
| Comment ça marche (T3-T4) | schéma du modèle, rôle de chaque bloc, les 5 variantes, astuces d'entraînement |
| Essayer le modèle | exemples guidés du test, bonne réponse vs réponse des 5 modèles, porte GMU, image + météo reçues, retrait d'une source |
| Résultats (T4) | AUC-PR au test, validation vs test, source retirée, porte GMU, explication du résultat négatif |
| Expériences MLflow | tous les runs, traçabilité (commit, données), comparaison de courbes, détail d'un run, bouton vers l'UI MLflow |
| Reproductibilité | pipeline DVC, garanties, Git/tags/CI, commandes pour tout reproduire |

## Récupérer les données (sans tout retélécharger)

Les données sont versionnées avec DVC ; le stockage distant est un dossier OneDrive partagé
(`projet7-dvc-storage`). Une fois ce dossier partagé et synchronisé sur votre machine :

```bash
git clone https://github.com/medali-chihi/deep_learning.git && cd deep_learning
dvc remote modify --local onedrive url "C:/chemin/vers/OneDrive/projet7-dvc-storage"
dvc pull           # récupère exactement la version des données du commit courant
```

Sans accès au dossier, `dvc repro` retélécharge tout depuis les sources publiques (~3 h).

## Intégration continue

[.github/workflows/ci.yml](.github/workflows/ci.yml) : à chaque push, installation, lint (ruff), tests (pytest),
`dvc repro` sur un échantillon réduit ([configs/ci_overrides.yaml](configs/ci_overrides.yaml) : 2 sites,
3 saisons, 8 images par site), y compris un entraînement court (1 époque, 1 graine) et l'évaluation.

## Étapes du pipeline (détail)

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
- **Label** : stress = 1 si NDMI moyen du patch (pixels clairs) < seuil **du mois** **et** pluie sur 30 j < 50 mm.
  Seuil NDMI = 40ᵉ percentile de chaque mois, calculé **sur les saisons de train uniquement**
  (720 échantillons, 19,4 % de stress ; détails dans [data/DATA_CARD.md](data/DATA_CARD.md)).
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
src/data/                  dataset multimodal (masques de présence), collate, augmentations
src/models/                encoders/ (CNN, GRU), fusion/ (none, late, concat, gmu), heads/, multimodal.py
src/train.py               entraînement d'une variante × graine, suivi MLflow
src/evaluate.py            évaluation unique sur le test, tableau comparatif, modalités masquées
app/demo.py                démo interactive Streamlit (lecture seule des sorties du pipeline)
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
