# Fiche de données (data card) — Projet 7 : stress hydrique du blé, nord-ouest tunisien

Version des données : celle de `dvc.lock` au tag `task4` (récupération : `dvc pull`, voir le README).
Rapport de statistiques généré automatiquement : `data/processed/reports/stats.md`.

## 1. Objet

Classification binaire du **stress hydrique** (0/1) de parcelles céréalières (Béja, Jendouba),
saisons novembre → mai, du 2019-11-01 au 2025-05-31. Un échantillon = un site à une date *t* :
un patch Sentinel-2 de 640 m × 640 m + la série météo / sol des 30 jours avant *t* + un label.

## 2. Sources et licences

| Source | Contenu utilisé | Accès | Licence / conditions |
|---|---|---|---|
| Sentinel-2 L2A (ESA Copernicus), COG d'Element84 Earth Search (STAC `sentinel-2-l2a`) | 10 bandes (10 et 20 m) + couche de classification SCL | public, sans compte | données Copernicus Sentinel libres et gratuites ; mention requise : « Contains modified Copernicus Sentinel data 2019-2025 » |
| NASA POWER (API journalière, communauté AG) | T2M, T2M_MAX, T2M_MIN, PRECTOTCORR, RH2M, ALLSKY_SFC_SW_DWN, WS2M, GWETTOP, GWETROOT | public, sans compte | données NASA libres ; remerciement au projet POWER du NASA Langley Research Center |
| ESA WorldCover 10 m 2021 (v200) | classe d'occupation du sol (40 = cropland) pour choisir les sites | public (S3), sans compte | CC BY 4.0 ; citer Zanaga et al., 2022 |

## 3. Volumes

| Zone | Contenu | Volume |
|---|---|---|
| `data/raw/sites.csv` | 12 sites (6 Béja, 6 Jendouba), cropland ≥ 75 %, espacés de ≥ 4,66 km | 12 lignes |
| `data/raw/meteo` | 12 sites × 2 069 jours (2019-10-02 → 2025-05-31), 0 valeur manquante | 6,1 Mo |
| `data/raw/sentinel2` | 1 042 patchs tentés : 720 gardés, 322 rejetés pour nuages (30,9 %), 0 erreur | 46 Mo |
| `data/interim` | réflectances, NDVI, NDMI, masques ; météo regroupée | 54 Mo |
| `data/processed` | 720 échantillons (image 9 × 64 × 64 + masque, météo 30 × 9, label) | 46 Mo |

| Split | Saisons | Échantillons | Stress |
|---|---|---|---|
| train | 2019-20 à 2022-23 | 475 | 96 (20,2 %) |
| validation | 2023-24 | 111 | 28 (25,2 %) |
| test | 2024-25 | 134 | 16 (11,9 %) |

Taux de rejet nuageux par site : de 17,8 % (jendouba_01) à 47,8 % (beja_03).

## 4. Prétraitements

1. **Sites** : grille WorldCover en carrés de 640 m ; 3 des 5 sites de départ étaient hors cultures
   (deux en ville, un en forêt) et ont été remplacés par le carré cropland le plus proche.
2. **Images** : lecture partielle des COG (patch 64 × 64 px), bandes 20 m rééchantillonnées sur la grille
   10 m (plus proche voisin) ; doublons de dates supprimés (version retraitée gardée) ; patch rejeté si
   > 30 % de nuages (SCL 3, 8, 9, 10, 11) ou > 5 % sans données (SCL 0, 1).
3. **Réflectance = DN × 0,0001, sans offset.** Les métadonnées STAC annoncent un offset de −0,1
   (baseline ≥ 04.00), mais l'eau du barrage de Sidi Salem vaut DN ≈ 50-200 en SWIR pour toutes les
   baselines : l'offset n'est pas présent dans les COG Earth Search.
4. **Indices** : NDVI = (nir − red) / (nir + red) ; NDMI = (nir08 − swir16) / (nir08 + swir16), moyennés
   sur les pixels clairs.
5. **Météo** : une ligne par jour, trous de ≤ 3 jours interpolés (aucun n'a été nécessaire).
6. **Alignement** : fenêtre météo [t − 30, t − 1], strictement avant l'image.
7. **Label** : stress = 1 si NDMI moyen < 40e percentile **du mois** (estimé sur le train)
   ET pluie cumulée sur 30 j < 50 mm. Seuils NDMI par mois : janv. 0,009 ; févr. 0,144 ; mars 0,213 ;
   avr. 0,238 ; mai −0,006 ; nov. −0,170 ; déc. −0,101.
8. **Anti-fuite** : nir08 et swir16 retirés de l'entrée image (entrée = 8 bandes + NDVI) ; seuils et
   normalisation estimés sur le train ; découpage par saison, sans jour commun entre ensembles.

## 5. Biais et limites connus

- **Label construit, pas observé** : règle NDMI + pluie, sans mesure de terrain. La pluie est dans le
  label, donc la modalité météo en « voit » directement une moitié.
- **Météo peu variée** : maille NASA POWER ≈ 0,5° × 0,625° ; les 12 sites ne donnent qu'environ 4 séries
  distinctes, identiques pour les sites d'une même maille.
- **Biais vers les jours clairs** : 30,9 % des images rejetées pour nuages ; les jours nuageux sont souvent
  pluvieux, donc moins de situations humides dans l'échantillon.
- **Cropland ≠ blé** : WorldCover 2021 repère les cultures en général, pour une seule année
  (rotations non prises en compte).
- **Gouvernorats approchés** par des rectangles, pas par les limites administratives.
- **Saisons hétérogènes** : de 11,7 % (2021-22) à 40,2 % (2022-23) de stress ; validation et test ne
  couvrent chacun qu'une saison.
- **Petit volume** : 720 échantillons, 16 cas de stress dans le test.

## 6. Usage prévu

Recherche et enseignement (projet de Deep Learning, ING5 Data Science, Université SESAME). Non validé
pour une décision agronomique réelle.

## 7. Déploiement et surveillance (T6)

- **Entrées en production** : un patch Sentinel-2 L2A (`.npz` : bandes en DN, couche SCL, noms des bandes)
  et/ou une série météo NASA POWER d'au moins 30 jours (`.csv`). L'une des deux peut manquer. Les mêmes
  fonctions qu'à l'entraînement s'appliquent (`src/preprocessing`, `src/alignment`) : même règle de rejet
  nuageux (> 30 %), même retrait de nir08 / swir16, mêmes statistiques de normalisation (train).
  Écart nul sur les 720 échantillons (test de cohérence).
- **Contrôles à l'entrée** : forme 64 × 64, type entier, bandes attendues, au moins 30 jours de météo,
  bornes physiques par variable (ex. pluie 0-500 mm, humidité relative 0-100 %). Une entrée invalide
  reçoit une erreur 422 qui nomme le champ.
- **Référence de dérive** (`reference.npz` du paquet, versionnée avec le modèle) : embeddings image et
  moyennes des canaux du **train**, moyennes météo du train, probabilités de la validation. Les seuils
  d'alerte sont calibrés sur des périodes tirées de la **saison de validation** : une saison normale ne doit
  pas déclencher d'alerte.
- **Données collectées en production** : journal minimisé (ni image brute, ni coordonnées, ni identifiant de
  parcelle, ni adresse IP), conservé 90 jours. Labels de retour (`/feedback`) reliés seulement à un
  identifiant de requête aléatoire. Voir `docs/IA_RESPONSABLE.md`.
- **Nouvelles données pour le réentraînement** : elles entrent par le même pipeline DVC (`dvc repro`) et
  reçoivent une nouvelle version de `dvc.lock`. La version des données est enregistrée comme tag de chaque
  version du modèle dans le registre (`data_samples_md5`, `data_splits_md5`).
- **Dérive simulée** (`reports/t6/scenario/`) : assombrissement progressif des réflectances, à partir des
  échantillons du test. Il imite un capteur qui vieillit ou une correction atmosphérique modifiée. Le NDVI
  est insensible à ce changement, la luminosité et les embeddings le détectent.
