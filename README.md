# Projet 7 — Surveillance agricole par télédétection (stress hydrique du blé)

Classification binaire du **stress hydrique** (0/1) sur des parcelles céréalières du nord-ouest tunisien
(Béja / Jendouba), saisons novembre → mai, du 2019-11-01 au 2025-05-31.

Un échantillon = **patch Sentinel-2 64×64 px (10 m)** d'un site à la date *t*
\+ **série météo / humidité du sol des 30 jours avant *t*** (NASA POWER) + **label**.

Sources (toutes accessibles sans compte) : Sentinel-2 L2A (Element84 Earth Search, STAC),
NASA POWER (API journalière), ESA WorldCover 2021 (sélection des sites cropland).
Détails, licences et biais : [data/DATA_CARD.md](data/DATA_CARD.md).

Livrables finaux : rapport [reports/final/RAPPORT_FINAL.pdf](reports/final/RAPPORT_FINAL.pdf), support de soutenance
[reports/final/SOUTENANCE.pptx](reports/final/SOUTENANCE.pptx) (notes de l'orateur incluses ; générateur dans
[tools/slides/](tools/slides/)), fiche modèle [reports/t6/package/MODEL_CARD.md](reports/t6/package/MODEL_CARD.md).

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

## Évaluation approfondie, optimisation et explicabilité (T5)

Étapes `t5_*` de `dvc.yaml`, paramètres `t5` de `configs/params.yaml`, code dans `src/t5/`, résultats dans
`reports/t5/`. Règle : **tous les choix sont faits sur les données de développement** (train 2019-23,
validation 2023-24) ; le test 2024-25 sert uniquement à rapporter.

| Partie | Étapes DVC | Contenu | Résultats |
|---|---|---|---|
| B · Optimisation | `t5_hpo_unimodal`, `t5_hpo_fusion`, `t5_sensitivity` | Optuna (TPE + élagage par la médiane), **30 essais par variante** (même budget pour les baselines), objectif = AUC-PR de validation ; lr encodeurs / fusion séparés, batch, d_h, dropout, modality dropout, poids des pertes auxiliaires, encodeurs pré-entraînés + dégel, profondeur (concat), porte (GMU) | `reports/t5/hpo/`, MLflow `projet7-t5-hpo` (1 run parent + 1 run imbriqué par essai) |
| | `t5_train_unimodal`, `t5_train_fusion` | meilleure configuration × **5 graines** | `models/t5/`, `reports/t5/runs/`, MLflow `projet7-t5-final` |
| A · Protocole | `t5_cv`, `t5_evaluate` | validation croisée **groupée par saison** (5 plis × 3 graines), IC 95 % par bootstrap stratifié, McNemar, Wilcoxon, ECE + température, ROC / PR, analyse d'erreurs | `reports/t5/eval/protocol.md` |
| C · Ablations | `t5_ablation@<nom>` | 12 configurations, un composant à la fois, 5 graines | `reports/t5/ablation/` |
| D · Robustesse | `t5_robustness`, `t5_shift` | modalité absente 0-100 %, bruit / flou / occlusion (image), bruit / aberrations / troncature (météo), modalités incohérentes, décalage temporel et géographique | `reports/t5/robustness/robustness.md` |
| E · Explicabilité | `t5_explain` | Shapley exact des modalités, EMAP, Integrated Gradients, Grad-CAM, occlusion, permutation, courbes suppression / insertion, randomisation en cascade, galerie | `reports/t5/xai/xai.md` |
| F · Modèle final | `t5_select` | critères déclarés (validation croisée, robustesse, latence p50/p95, taille), quantification int8, registre MLflow (alias `champion`), fiche modèle | `reports/t5/selection/`, `reports/t5/MODEL_CARD.md` |

```bash
dvc repro t5_select                          # toute la T5 (≈ 2 h sur CPU, 20 cœurs)
dvc repro t5_hpo_fusion@gmu                  # une seule étude Optuna
python -m src.t5.experiments ablation --name sans_pertes_aux
mlflow ui --backend-store-uri sqlite:///mlflow.db   # expériences projet7-t5-* et registre « projet7-stress-hydrique »
```

## Mise en production et monitoring (T6)

Étapes `t6_*` de `dvc.yaml`, paramètres `t6` de `configs/params.yaml`, code dans `src/serving/` (API) et
`src/monitoring/` (dérive, scénario, réentraînement), résultats dans `reports/t6/`.
Architecture détaillée : [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ; risques et données personnelles :
[docs/IA_RESPONSABLE.md](docs/IA_RESPONSABLE.md) ; fiche modèle : [reports/t6/package/MODEL_CARD.md](reports/t6/package/MODEL_CARD.md).

### Lancer le service complet

```bash
dvc pull                      # données + paquet du modèle (models/t6/package)
docker compose up --build     # mlflow, register, api, monitor, ui, prometheus, grafana
```

| Adresse | Service |
|---|---|
| http://localhost:8501 | interface Streamlit (prédire, expliquer, envoyer un flux dérivé) |
| http://localhost:8000/docs | API FastAPI (documentation interactive) |
| http://localhost:5000 | MLflow (registre `projet7-stress-hydrique`, alias `champion`) |
| http://localhost:3000 | Grafana, tableau « Projet 7 » (service + dérive) |
| http://localhost:9090 | Prometheus (métriques et alertes) |

Au premier démarrage, le service `register` enregistre le paquet ONNX comme `champion` si le registre est
vide. L'API télécharge toujours le modèle **depuis le registre**, par son alias, jamais depuis un fichier copié.

### Points d'accès

| Méthode | Chemin | Rôle |
|---|---|---|
| POST | `/predict` | `image` (.npz : `bands`, `scl`, `band_names`), `meteo` (.csv, ≥ 30 jours), `date` ; l'une des modalités peut manquer. Réponse : prédiction, probabilité, confiance, mode, modalités utilisées / manquantes, version du modèle, avertissements |
| POST | `/explain` | mêmes entrées ; Shapley des modalités, importance des variables météo et des canaux, carte d'occlusion |
| POST | `/feedback` | label réel (différé) d'une prédiction, pour la performance en production |
| GET | `/health`, `/model-info`, `/model-card`, `/metrics` | état, version et traçabilité, fiche modèle, métriques Prometheus |

```bash
curl -F image=@ui/examples/stress_1.npz -F meteo=@ui/examples/stress_1.csv -F date=2024-11-08 \
     http://localhost:8000/predict
```

### Étapes et commandes

| Partie | Étape / commande | Contenu | Résultats |
|---|---|---|---|
| A · Paquet | `t6_package` | export ONNX (fusion + repli météo seule), non-régression ONNX vs PyTorch, seuils par mode choisis sur la validation, référence de dérive | `models/t6/package/`, `reports/t6/package/` |
| A · Registre | `t6_register` | version MLflow avec tags commit Git + version des données DVC ; alias `champion` | `reports/t6/registry.json` |
| B · Charge | `t6_load` | latence p50 / p95 et débit à 1, 4 et 8 requêtes simultanées | `reports/t6/load/load.md` |
| D · Dérive | `t6_scenario` | flux de 12 périodes, assombrissement progressif des images dès la période 4, labels différés ; alertes | `reports/t6/scenario/scenario.md`, `derive.png` |
| D · Réentraînement | `t6_retrain` | si alerte : challenger ajusté sur données dérivées, comparé au champion, promu si critères | `reports/t6/retrain/decision.md` |

```bash
dvc repro t6_retrain                                       # toute la T6 hors Docker
pytest tests/test_t6.py -q                                 # API, ONNX, cohérence, dérive, promotion
python -m src.monitoring.scenario --url http://localhost:8000   # rejouer le scénario contre la pile Docker
python -m src.serving.registry promote --version 3         # promotion manuelle ; retour arrière : alias « precedent »
```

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
| Évaluation approfondie (T5) | protocole et tests, études Optuna, ablations, robustesse (test en direct), explications, modèle final et fiche modèle |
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

## Intégration et déploiement continus

[.github/workflows/ci.yml](.github/workflows/ci.yml), à chaque push :

1. lint (ruff), tests (pytest), `dvc repro` sur un échantillon réduit
   ([configs/ci_overrides.yaml](configs/ci_overrides.yaml) : 2 sites, 3 saisons, 8 images par site), de la
   collecte jusqu'au paquet ONNX et au scénario de dérive ;
2. construction des images `api`, `monitor` et `ui`, démarrage de `mlflow + register + api`, test de
   `/health`, `/predict` (nominal, image absente, requête vide -> 422) et `/metrics` ;
3. sur `main` et sur les tags `v*` : publication des images sur GitHub Container Registry
   (`ghcr.io/<propriétaire>/projet7-{api,monitor,ui}`) ; sur un tag `v*`, release avec l'archive de
   déploiement (`deploy.sh` : `docker compose pull` puis `up -d` sur la machine cible).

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
src/t5/                    T5 : optimize.py (Optuna), experiments.py (final, cv, ablation, shift, sensibilité),
                           evaluate.py (protocole), robustness.py, explain.py (XAI), select.py (modèle final)
app/demo.py                démo interactive Streamlit (lecture seule des sorties du pipeline)
src/serving/               T6 : features.py (prétraitement partagé), export.py (ONNX), registry.py (MLflow),
                           model.py (ONNX Runtime), schemas.py (Pydantic), api.py (FastAPI), observability.py
src/monitoring/            T6 : drift.py, service.py (monitor), scenario.py, retrain.py, load_test.py, stream.py
ui/app.py                  interface Streamlit cliente de l'API (exemples dans ui/examples/)
docker/, docker-compose.yml  images multi-étapes non root ; pile api + ui + mlflow + monitor + prometheus + grafana
monitoring/                configuration Prometheus (alertes) et Grafana (tableau provisionné)
docs/                      ARCHITECTURE.md (+ schéma), IA_RESPONSABLE.md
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
