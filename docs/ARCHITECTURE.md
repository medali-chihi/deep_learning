# Architecture du système — projet 7 (stress hydrique du blé)

![Architecture](architecture.png)

Schéma régénéré par `python tools/make_architecture.py`.

## 1. Vue d'ensemble

| Bloc | Rôle | Code / configuration | Tâche |
|---|---|---|---|
| Collecte | Sentinel-2 L2A (STAC Earth Search), NASA POWER, ESA WorldCover | `src/ingestion/` | T1-T2 |
| DataOps | validation, prétraitement, alignement, label, découpage par saison ; pipeline DVC | `src/validation`, `src/preprocessing`, `src/alignment`, `src/splitting`, `dvc.yaml` | T2-T3 |
| Modèles | encodeurs CNN (image) et GRU (météo), fusions none / tardive / concat / GMU | `src/models/`, `src/train.py` | T3-T4 |
| Évaluation | Optuna, validation croisée par saison, ablations, robustesse, XAI, sélection | `src/t5/` | T5 |
| Paquet d'inférence | export ONNX, non-régression, seuils par mode, référence de dérive | `src/serving/export.py` | T6-A |
| Registre | MLflow Model Registry, alias `champion` / `challenger` / `precedent` | `src/serving/registry.py` | T6-A |
| Service | API FastAPI (ONNX Runtime) + interface Streamlit | `src/serving/api.py`, `ui/app.py` | T6-B |
| Conteneurs, CI/CD | Dockerfile multi-étapes, `docker-compose.yml`, GitHub Actions -> GHCR | `docker/`, `.github/workflows/ci.yml` | T6-C |
| Monitoring | métriques service (Prometheus, Grafana), dérive par modalité, performance réelle | `src/monitoring/`, `monitoring/` | T6-D |
| Réentraînement | challenger sur nouvelles données, comparaison, promotion | `src/monitoring/retrain.py` | T6-D |

## 2. Cohérence entraînement / inférence

L'API ne réécrit aucun prétraitement : `src/serving/features.py` appelle les fonctions de l'entraînement.

1. `src/preprocessing/sentinel2.py` : `patch_status` (rejet si > 30 % de nuages ou > 5 % sans données) et
   `process_arrays` (réflectance = DN × 1e-4, NDVI, masque des pixels clairs).
2. `src/alignment/build_samples.py` : `image_channels` (retrait de nir08 et swir16, anti-fuite).
3. `src/preprocessing/meteo.py` : `clean_daily` (valeurs manquantes, interpolation de trous ≤ 3 jours) ;
   fenêtre `[t-30, t-1]`.
4. `src/preprocessing/normalize.py` : `NormStats`, normalisation avec les statistiques du train. Le
   `MultimodalDataset` de l'entraînement utilise la même classe.

Le test `tests/test_t6.py::test_inference_preprocessing_matches_training_pipeline` refait les 720 échantillons à partir
des données brutes avec le chemin de l'API. L'écart avec les tenseurs d'entraînement est **nul**.

## 3. Du modèle entraîné au modèle servi

```
models/t5/concat_s42.pt ──┐
models/t4/meteo_only.pt ──┴─> ServingGraph (PyTorch) ──torch.onnx.export──> model.onnx
                                                        │   + métadonnées serving_config (seuils, normalisation…)
                                                        └─> non-régression ONNX Runtime vs PyTorch (tous les modes)
model.onnx + reference.npz + MODEL_CARD.md ──mlflow.onnx.log_model──> registre, version N
     tags : git_commit, dvc_lock_md5, data_samples_md5, data_splits_md5 ; alias champion
```

Un seul graphe ONNX contient le modèle de fusion **et** le repli météo seule. L'API choisit le mode :

| Image | Météo | Mode | Modèle |
|---|---|---|---|
| valide | présente | `fusion` | concaténation |
| valide | absente | `image_seule` | concaténation + jeton appris de modalité absente |
| absente ou rejetée | présente | `meteo_seule` | repli météo seule (T4/T5) |
| absente | absente | — | erreur 422 |

Température et seuil sont propres à chaque mode. Ils sont choisis sur la validation : plus grand seuil
gardant un rappel ≥ 0,8.

## 4. Déploiement : `docker compose up`

| Service | Image | Port | Rôle |
|---|---|---|---|
| `mlflow` | `ghcr.io/mlflow/mlflow:v3.1.4` | 5000 | suivi + registre (SQLite, artefacts servis) |
| `register` | image `api` | — | enregistre le paquet comme champion si le registre est vide, puis s'arrête |
| `api` | `projet7-api` | 8000 | FastAPI ; télécharge l'alias `champion` au démarrage et le vérifie toutes les 60 s |
| `monitor` | `projet7-monitor` | 8001 | lit le journal minimisé, calcule la dérive par période, expose des jauges Prometheus |
| `ui` | `projet7-ui` | 8501 | Streamlit, client HTTP de l'API |
| `prometheus` | `prom/prometheus:v3.5.0` | 9090 | collecte, règles d'alerte (`monitoring/prometheus/alerts.yml`) |
| `grafana` | `grafana/grafana:12.1.1` | 3000 | tableau « Projet 7 » provisionné (22 panneaux) |

Images : construction multi-étapes, `python:3.9-slim-bookworm`, dépendances figées
(`docker/requirements-*.txt`), utilisateur non root (uid 10001), `HEALTHCHECK`. L'image API ne contient
pas PyTorch : ONNX Runtime suffit (image de 617 Mo ; PyTorch seul pèse plus d'1 Go installé).

**Cible de déploiement.** La pile complète (7 conteneurs, registre persistant, Prometheus, Grafana) vise
une machine unique : poste de l'équipe ou serveur de l'université. Une offre gratuite d'hébergement
n'accepte qu'un seul conteneur, sans volume persistant. Le job `deploy` de la CI publie une archive de
release (compose, configuration, paquet du modèle) ; sur la machine cible, `./deploy.sh` tire les images
de GHCR et relance la pile.

## 5. CI/CD (`.github/workflows/ci.yml`)

1. **lint-test-pipeline** : ruff ; pytest ; pipeline DVC réduit (`configs/ci_overrides.yaml`), du
   téléchargement jusqu'au paquet ONNX et au scénario de dérive ; test de cohérence entraînement / inférence.
2. **images** : construction des images `api`, `monitor` et `ui`. La pile `mlflow + register + api` est
   lancée et testée : `/health`, `/predict` nominal, image absente (mode `meteo_seule`), requête vide
   (422), `/metrics`. Sur `main` ou sur un tag `v*`, les images sont publiées sur GHCR.
3. **deploy** (tags `v*`) : release GitHub avec l'archive de déploiement.

## 6. Monitoring et boucle de réentraînement

- **Service** : métriques Prometheus de l'API (requêtes, erreurs, latence, modes, modalités manquantes,
  distribution des probabilités, version chargée) et ressources des conteneurs.
- **Dérive**, calculée par période par `src/monitoring/drift.py` :
  - image : MMD² des embeddings et luminosité moyenne ;
  - météo : KS maximal sur les 9 variables ;
  - prédictions : PSI ;
  - taux d'images manquantes ;
  - performance réelle (rappel, précision, AUC-PR) à partir des labels qui arrivent avec retard (`/feedback`).
- **Seuils** : quantile 99 % sur des périodes tirées de la saison de validation. Une nouvelle saison
  différente du train ne déclenche donc pas d'alerte à elle seule. Une alerte demande **2 périodes de suite**.
- **Boucle** : alerte -> nouvelles données versionnées (DVC) -> ajustement fin -> challenger enregistré ->
  comparaison au champion (validation propre et dérivée) -> promotion de l'alias si gain ≥ 0,02 sur les
  données dérivées sans perte > 0,02 sur les données propres -> l'API recharge sans redémarrer ;
  l'ancienne version prend l'alias `precedent`.
