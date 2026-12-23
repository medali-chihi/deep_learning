<div class="cover">

# Détection du stress hydrique du blé par fusion d'images Sentinel-2 et de données météorologiques

**Rapport final du projet 7 — de la collecte des données au service surveillé**

Module Deep Learning — ING5 Data Science — Université SESAME — A.U. 2026-2027

Binôme : Mohamed Ali Chihi et Rami Boukchim

Encadrante : Aroua Hedhili

Dépôt : `github.com/medali-chihi/deep_learning`, tag `v1.0`

</div>

<div class="pagebreak"></div>

## Sommaire

1. Introduction : problème, enjeux, intérêt de la multimodalité
2. Données : sources, collecte, préparation
3. Architecture DataOps / MLOps du système complet
4. État de l'art de la fusion et choix de l'approche
5. Modèles, entraînement et premiers résultats
6. Évaluation approfondie, robustesse et explicabilité
7. Déploiement, monitoring et réentraînement
8. IA responsable : risques, biais, données personnelles
9. Bilan critique, limites, perspectives ; répartition du travail

Annexes : A. fiche modèle ; B. fiche de données ; C. guide de reproduction ; D. références.

<div class="pagebreak"></div>

## 1. Introduction

### 1.1 Problème

Les céréales du nord-ouest tunisien (gouvernorats de Béja et de Jendouba) sont cultivées en sec. Leur rendement
dépend de la pluie d'hiver et de printemps. Un **stress hydrique**, c'est-à-dire un manque d'eau disponible pour la
plante, réduit la croissance du blé, et un stress au tallage ou à la montaison se traduit directement en perte de
rendement. Le détecter tôt permet de prioriser les visites de terrain, d'avancer une irrigation d'appoint quand elle
existe, ou d'anticiper une mauvaise récolte.

Nous traitons une tâche de **classification binaire** : pour une parcelle à une date *t* de la saison
novembre → mai, la parcelle est-elle en stress hydrique (1) ou non (0) ? Un échantillon réunit deux modalités :

| Modalité | Contenu | Tenseur |
|---|---|---|
| Image | patch Sentinel-2 L2A de 640 m × 640 m (64 × 64 pixels à 10 m) à la date *t* : 8 bandes de réflectance + NDVI, et un masque des pixels clairs | `[9, 64, 64]` + `[64, 64]` |
| Série météo / sol | 30 jours avant *t* (NASA POWER) : températures moyenne, minimale et maximale, pluie, humidité de l'air, rayonnement, vent, humidité du sol en surface et en profondeur | `[30, 9]` |

### 1.2 Enjeux

- **Absence de vérité terrain.** Aucune mesure de stress n'existe à l'échelle des parcelles sur six saisons. Le label
  est donc **construit** par une règle agronomique à partir des données (section 2.3). C'est la principale limite
  du projet, et elle conditionne toute l'interprétation des résultats.
- **Peu de données.** 12 parcelles, 6 saisons, 720 échantillons après filtrage des nuages, dont 140 cas de stress.
- **Données manquantes par nature.** 31 % des images sont inutilisables à cause des nuages, alors que la météo est
  toujours disponible. Le système doit fonctionner avec une seule modalité.
- **Décalage entre saisons.** La part de stress varie de 12 % à 40 % selon l'année. Un modèle appris sur quatre
  saisons doit servir sur la suivante.

### 1.3 Intérêt de la multimodalité

Les deux sources sont **complémentaires**. L'image mesure l'état de la végétation à la date *t* (vigueur, teneur en
eau des feuilles via le SWIR et le red-edge), mais elle ne dit pas pourquoi la plante est dans cet état, et elle
manque quand il y a des nuages. La météo décrit la cause (pluie, chaleur, humidité du sol), mais à une maille de
50 km : elle ne voit ni l'état réel de la parcelle, ni les différences entre parcelles voisines. Notre question
scientifique est donc : **la fusion image + météo fait-elle mieux que chaque source seule, et reste-t-elle utilisable
quand une source manque ?**

### 1.4 Démarche et contributions

Le projet a suivi six tâches. Chaque tâche réutilise le dépôt et le pipeline des précédentes.

| Tâche | Contenu | Résultat principal |
|---|---|---|
| T1 | étude des sources | Sentinel-2 L2A, NASA POWER, ESA WorldCover : libres, sans compte, couvrant 2019-2025 |
| T2 | collecte et préparation | 720 échantillons alignés, label construit, contrôles anti-fuite |
| T3 | pipeline DataOps, étude de la fusion | pipeline DVC de 10 étapes, testé en CI ; GMU retenue a priori |
| T4 | modèles et entraînement | 5 variantes × 3 graines ; fusion meilleure en validation, météo seule meilleure au test |
| T5 | évaluation, optimisation, XAI | validation croisée par saison : la fusion est significativement meilleure ; concaténation retenue |
| T6 | déploiement et monitoring | API ONNX, `docker compose`, CI/CD, monitoring de la dérive, boucle de réentraînement |

Les principaux apports sont : (1) un jeu de données multimodal reproductible de bout en bout ; (2) une comparaison
rigoureuse de quatre stratégies de fusion, qui **corrige** une conclusion erronée de T4 ; (3) un service complet qui
gère la modalité manquante, explique ses prédictions et surveille sa propre dérive.

## 2. Données

### 2.1 Sources (T1)

| Source | Usage | Justification | Licence |
|---|---|---|---|
| **Sentinel-2 L2A** (ESA Copernicus), via le catalogue STAC d'Earth Search (Element84), fichiers COG | patchs image | 10 m de résolution, revisite de 5 jours, bandes red-edge et SWIR sensibles à l'eau de la végétation ; lecture partielle des COG, donc seulement le patch utile est téléchargé | Copernicus, libre (mention obligatoire) |
| **NASA POWER** (API journalière, communauté AG) | météo et humidité du sol | série quotidienne continue depuis 1981, variables agronomiques prêtes à l'emploi, sans compte | NASA, libre |
| **ESA WorldCover 2021** (10 m) | choix des parcelles | garantit que les sites sont des cultures (classe 40) | CC BY 4.0 |

Nous avons écarté Landsat (30 m, revisite de 16 jours), MODIS (250 m à 1 km, trop grossier pour une parcelle) et
les stations météo de l'INM (pas d'accès ouvert à des séries quotidiennes complètes). ERA5 aurait donné une météo
plus fine (≈ 30 km), mais son accès demande un compte et un délai de traitement, sans changer l'ordre de grandeur.

### 2.2 Collecte et préparation (T2)

![](figures/donnees.png)
<p class="caption">Figure 1 — (a) Les 12 sites (6 à Béja, 6 à Jendouba). (b) Échantillons par saison et part de stress ; découpage par saison.</p>

**Sites.** Une grille WorldCover de carrés de 640 m donne la fraction de cultures. Nous gardons 12 sites avec au moins
75 % de cultures, espacés de plus de 4,6 km. Trois des cinq points de départ choisis à la main n'étaient pas des
cultures (deux en ville, un en forêt) : ils ont été remplacés automatiquement par le carré cultivé le plus proche.
Sans ce contrôle, une partie des données aurait décrit autre chose que du blé.

**Images.** Pour chaque passage Sentinel-2 entre le 1ᵉʳ novembre et le 31 mai, nous lisons un patch de 64 × 64
pixels autour du site. Les bandes à 20 m sont rééchantillonnées à 10 m. La couche SCL classe chaque pixel (nuage,
ombre, neige, sans donnée). Un patch est **rejeté** s'il a plus de 30 % de nuages ou plus de 5 % de pixels sans
donnée : 322 patchs sur 1 042 (30,9 %), de 18 % à 48 % selon le site. La réflectance vaut DN × 10⁻⁴ **sans
l'offset** de −0,1 annoncé par les métadonnées : un test sur l'eau du barrage de Sidi Salem (DN de 50 à 200 en
SWIR, donc réflectance négative avec l'offset) montre que les COG Earth Search ne le contiennent pas.

**Météo.** Neuf variables par jour et par site, de 2019 à 2025, sans valeur manquante. Le prétraitement prévoit
d'interpoler les trous de 3 jours au plus et de rejeter au-delà.

**Alignement.** À chaque image de date *t* on associe la fenêtre météo **[t − 30, t − 1]**, strictement avant
l'image, comme en conditions réelles.

### 2.3 Le label

> **Stress = 1** si le NDMI moyen du patch est inférieur au **40ᵉ percentile du mois** (estimé sur les saisons
> d'entraînement) **et** si la pluie cumulée sur 30 jours est inférieure à **50 mm**.

Le NDMI, (nir08 − swir16) / (nir08 + swir16), mesure la teneur en eau de la végétation (Gao, 1996). Un seuil
**par mois** est nécessaire, car le NDMI suit le cycle du blé : bas en novembre-décembre (sol presque nu), haut en
mars-avril. La condition de pluie évite d'étiqueter « stress » une parcelle peu couverte mais bien arrosée. Une
première version (NDMI sous le 30ᵉ percentile global et pluie inférieure à 20 mm) ne donnait que 4,9 % de stress et
aucun cas au test ; elle a été recalibrée avant tout entraînement.

![](figures/exemples.png)
<p class="caption">Figure 2 — Un échantillon sain (pluie de 121 mm) et un échantillon en stress (31 mm, NDMI sous le seuil du mois), saison de test.</p>

**Conséquence à garder en tête.** La pluie entre dans le label. La modalité météo « voit » donc directement une
moitié de la règle, ce qui l'avantage mécaniquement par rapport à l'image.

### 2.4 Prévention des fuites

1. **nir08 et swir16 sont retirées de l'image d'entrée.** Sinon le réseau pourrait recalculer le NDMI, donc le
   label. L'entrée garde 8 bandes (bleu, vert, rouge, trois red-edge, nir, swir22) et le NDVI.
2. La fenêtre météo s'arrête la veille de l'image.
3. **Découpage par saison** : entraînement 2019-2023 (4 saisons, 475 échantillons, 20 % de stress), validation
   2023-24 (111, 25 %), test 2024-25 (134, **12 %, 16 cas de stress**). Aucun jour n'est commun à deux ensembles.
4. Les seuils du label et les statistiques de normalisation sont estimés sur l'entraînement seulement.

### 2.5 Contrôles de qualité automatiques

Deux étapes du pipeline vérifient les données et **arrêtent le pipeline** si un contrôle critique échoue. Les
contrôles non critiques produisent une alerte dans le rapport.

| Étape | Contrôles | Critique |
|---|---|---|
| `validate_raw` (données brutes) | au moins 2 sites ; pour chaque site, fichier météo présent, colonnes attendues, une ligne par jour, part de valeurs manquantes ≤ 1 %, bornes physiques (par exemple pluie de 0 à 300 mm/j) ; pas de doublon (site, date) Sentinel-2 ; au moins 20 patchs par site ; dimensions, types et bandes des patchs | oui |
| | taux de rejet nuageux ≤ 60 % | alerte |
| `validate_processed` (échantillons) | clé (site, date) unique ; sites connus ; **fenêtre météo strictement avant l'image** ; label binaire ; **bandes du label absentes de l'entrée image** ; image, météo et label valides pour chaque échantillon ; ensembles non vides, saisons attendues, **disjoints, sans chevauchement temporel des fenêtres** | oui |
| | les deux classes présentes dans chaque ensemble | alerte |

Les règles anti-fuite de la section 2.4 sont donc vérifiées à chaque exécution, et pas seulement documentées.
Un rapport de statistiques (`data/processed/reports/stats.md`) est régénéré à chaque fois.

### 2.6 Fiche de données

La fiche complète (annexe B, `data/DATA_CARD.md`) suit le modèle des *datasheets* (Gebru et al., 2021) : sources et
licences, volumes, prétraitements, biais connus et usage prévu, et depuis T6 les conditions d'utilisation en
production. Les biais principaux sont : un label construit, une météo grossière (les 12 sites ne correspondent qu'à
environ **4 séries météo distinctes**), un biais vers les jours clairs, et « cultures » au lieu de « blé ».

## 3. Architecture DataOps / MLOps du système complet

![](../../docs/architecture.png)
<p class="caption">Figure 3 — Le système complet : collecte, pipeline DVC, entraînement, registre MLflow, service, monitoring et réentraînement.</p>

### 3.1 Principes

Le système suit les recommandations de Sculley et al. (2015) et de Kreuzberger et al. (2023) : tout ce qui produit un
résultat est **versionné, déclaré et testé**.

| Principe | Mise en œuvre |
|---|---|
| Un seul point de vérité pour les paramètres | `configs/params.yaml` : chemins, seuils, hyperparamètres, budgets ; aucun seuil dans le code |
| Pipeline déclaratif | `dvc.yaml` : 10 étapes de données, puis l'entraînement (T4), 54 étapes T5 et 5 étapes T6 ; `dvc repro` ne relance que ce qui a changé |
| Données versionnées | DVC, stockage distant partagé ; `dvc pull` redonne exactement les données d'un commit |
| Expériences tracées | MLflow : configuration, commit Git, empreinte de `dvc.lock`, courbes, métriques, artefacts |
| Modèles versionnés | registre MLflow `projet7-stress-hydrique`, alias `champion` / `challenger` / `precedent` |
| Qualité vérifiée | 75 tests pytest ; ruff ; contrôles de qualité des données qui arrêtent le pipeline |
| Intégration et déploiement continus | GitHub Actions : tests, pipeline réduit, images Docker testées, publication GHCR, release |

### 3.2 Le pipeline de données

```
sites ─► ingest_meteo ─► ingest_sentinel2 ─► validate_raw ─► preprocess_meteo ─► preprocess_sentinel2
      ─► build_samples ─► split ─► validate_processed ─► report
      ─► train@<variante>-<graine> (T4) ─► t5_* (T5) ─► t6_package ─► t6_register ─► t6_load / t6_scenario ─► t6_retrain
```

Chaque étape déclare ses entrées, ses paramètres et ses sorties. Les téléchargements sont mis en cache (identifiant de
scène et position du site) : relancer une étape ne retélécharge rien. La CI exécute le même pipeline sur un
échantillon réduit (2 sites, 3 saisons, 8 images par site, 1 époque), de la collecte jusqu'au scénario de dérive.

### 3.3 Cohérence entre entraînement et inférence

Une erreur fréquente en production est de réécrire le prétraitement dans le service, avec de petites différences.
Nous l'évitons par construction : l'API appelle les **mêmes fonctions** que le pipeline (`src/preprocessing`,
`src/alignment`), et une seule classe applique la normalisation (`NormStats`), à l'entraînement comme à l'inférence.
Un test refait les 720 échantillons à partir des fichiers bruts par le chemin de l'API et les compare aux tenseurs
d'entraînement : l'écart maximal est **nul**.

## 4. État de l'art de la fusion et choix de l'approche (T3)

### 4.1 Où fusionner ?

La littérature distingue trois familles (Baltrušaitis et al., 2019) :

| Famille | Principe | Avantages | Limites |
|---|---|---|---|
| **Précoce** (au niveau des données) | concaténer les entrées brutes | simple | impossible ici : une image 64 × 64 et une série 30 × 9 n'ont pas la même structure |
| **Tardive** (au niveau des décisions) | un modèle par modalité, on combine les probabilités | robuste à une modalité absente, modèles indépendants | ne modélise aucune interaction entre modalités |
| **Intermédiaire** (au niveau des représentations) | chaque encodeur produit un vecteur, un module les combine | interactions apprises, entraînement de bout en bout | demande de gérer la modalité absente et le déséquilibre entre modalités |

Les modules de fusion intermédiaire vont du plus simple au plus expressif :

- **Concaténation** suivie d'un MLP : la base de référence.
- **Produit tensoriel** (Tensor Fusion Network, Zadeh et al., 2017) : modélise les interactions d'ordre 2, mais
  le nombre de paramètres explose.
- **Modulation** (FiLM, Perez et al., 2018) : une modalité produit un gain et un biais qui modulent les cartes de
  l'autre.
- **Portes** (Gated Multimodal Unit, Arevalo et al., 2017) : une porte *z* apprise pondère chaque modalité
  échantillon par échantillon, `h = z ⊙ tanh(W_I e_I) + (1 − z) ⊙ tanh(W_M e_M)`.
- **Attention croisée** et *transformers* multimodaux (par exemple les goulots d'attention de Nagrani et al., 2021) :
  très expressifs, mais conçus pour des millions d'exemples.

En télédétection agricole, les travaux combinent le plus souvent des séries d'images et de météo par des CNN et des
réseaux récurrents (You et al., 2017 ; Kamilaris et Prenafeta-Boldú, 2018), généralement par concaténation des
représentations.

Deux difficultés propres à la fusion nous concernent directement :

- **Le déséquilibre entre modalités** (Wang et al., 2020) : un réseau multimodal peut apprendre surtout de la
  modalité la plus facile, ici la météo, et sous-exploiter l'autre.
- **La modalité absente** : le *modality dropout* (ModDrop, Neverova et al., 2016) cache une modalité au hasard
  pendant l'entraînement, pour que le réseau sache prédire sans elle.

### 4.2 Choix en T3

Avec 475 exemples d'entraînement, les approches à attention ou à produit tensoriel n'étaient pas raisonnables. Nous
avons prototypé trois fusions (concaténation, FiLM, GMU) et retenu **a priori la GMU** pour trois raisons :

1. sa porte est **interprétable**, puisqu'elle mesure la part de chaque modalité par échantillon ;
2. elle peut baisser le poids d'une image nuageuse ou d'une météo trompeuse ;
3. elle a peu de paramètres de plus qu'une concaténation.

FiLM, qui suppose une modalité « principale » modulée par l'autre et dont l'effet est plus difficile à lire, a
été abandonnée en T4. La fusion tardive et la concaténation ont été
gardées **comme références** : un modèle de fusion ne vaut que s'il bat ces bases simples.

Trois mécanismes ont été conçus dès T3 et gardés ensuite :

- un **jeton appris « modalité absente »**, qui remplace la représentation d'une modalité manquante ;
- le **modality dropout** (image cachée dans 20 % des cas, météo dans 10 %, jamais les deux) ;
- des **têtes auxiliaires** unimodales dans la perte, `L = BCE + 0,3 × ½ (BCE_image + BCE_météo)`, pour obliger chaque
  encodeur à apprendre seul. Elles visent le déséquilibre entre modalités.

La section 6 montre que cette préférence pour la GMU n'a **pas** résisté à l'évaluation : le choix final est la
concaténation.

## 5. Modèles, entraînement et premiers résultats (T4)

### 5.1 Architecture commune

```
image [10, 64, 64] ─► CNN, 3 blocs conv-BN-ReLU + pooling (largeur 32) ─► e_I ∈ R⁶⁴ ─┐
(9 canaux + masque)                                                                 ├─► fusion ─► h ∈ R⁶⁴ ─► MLP ─► P(stress)
météo [30, 9]     ─► GRU 1 couche (64 unités), dernier état caché      ─► e_M ∈ R⁶⁴ ─┘
```

Les cinq variantes partagent les encodeurs et la tête. Seul le module de fusion change, ce qui isole son effet :

| Variante | Modalités | Fusion | Paramètres |
|---|---|---|---|
| `image_only` | image | aucune | 105 921 |
| `meteo_only` | météo | aucune | 20 737 |
| `late` | les deux | moyenne des probabilités de deux modèles unimodaux | 126 658 |
| `concat` | les deux | concaténation + couche dense | 132 931 |
| `gmu` | les deux | Gated Multimodal Unit | 141 123 |

Le masque des pixels clairs entre comme 10ᵉ canal : le CNN sait où l'image est fiable. Le GRU lit la série dans
l'ordre chronologique, ce qui convient à une fenêtre courte de 30 pas.

### 5.2 Entraînement

AdamW (lr 10⁻³, weight decay 10⁻⁴), batch de 32, au plus 60 époques, écrêtage du gradient à 1, réduction du taux
d'apprentissage sur plateau, **arrêt anticipé sur l'AUC-PR de validation**. La perte BCE est pondérée par le rapport
négatifs / positifs pour compenser le déséquilibre des classes. Les augmentations préservent le label : symétries et
rotations de 90° de l'image, bruit léger sur la météo **sauf sur la pluie**, qui définit le label. Le seuil de
décision est choisi sur la validation (F1 maximal). L'**AUC-PR** est la métrique principale : avec 12 % de positifs
au test, l'exactitude et même la ROC-AUC sont trop optimistes.

Chaque entraînement est une étape DVC (`train@gmu-42`…) et un run MLflow : configuration, commit Git, empreinte des
données, courbes par époque, matrice de confusion et meilleur point de contrôle.

![](../plots/learning_curves.png)
<p class="caption">Figure 4 — Courbes d'apprentissage (3 graines) : perte d'entraînement (bleu) et de validation (orange), AUC-PR de validation (vert).</p>

### 5.3 Résultats et premier diagnostic

| Modèle | AUC-PR validation | AUC-PR test (moyenne ± écart-type, 3 graines) | ROC-AUC test | F1 test |
|---|---|---|---|---|
| image seule | 0,684 | 0,365 ± 0,030 | 0,870 | 0,456 |
| **météo seule** | 0,666 | **0,736 ± 0,036** | 0,890 | 0,480 |
| fusion tardive | 0,847 | 0,533 ± 0,123 | 0,892 | 0,205 |
| concaténation | **0,900** | 0,632 ± 0,087 | 0,931 | 0,039 |
| GMU | 0,889 | 0,663 ± 0,148 | **0,932** | 0,334 |

AUC-PR d'un classifieur aléatoire au test : 0,119.

Le résultat est **contradictoire**. En validation, les fusions dominent nettement (0,85 à 0,90 contre 0,67 à 0,68).
Au test, la météo seule gagne. Pourtant les fusions utilisent bien les deux sources : la GMU tombe de 0,663 à 0,208
sans image et à 0,328 sans météo. Sa porte donne en moyenne 33 % de poids à l'image sur les cas de stress et 51 % sur
les cas sains.

Nous avions avancé quatre explications, que T5 devait trancher :

1. une seule saison pour valider et une seule pour tester, alors que les saisons diffèrent fortement ;
2. seulement 16 cas de stress au test, donc une forte variance ;
3. un seuil choisi sur la validation (25 % de stress) trop strict pour le test (12 %) : la concaténation classe bien
   (ROC-AUC 0,931) mais son F1 est de 0,04 ;
4. la pluie, présente dans le label, avantage la météo.

Les modèles de T4 ont aussi été entraînés avec des hyperparamètres par défaut, identiques pour toutes les variantes.
Ce n'est pas équitable pour des architectures de tailles très différentes.

## 6. Évaluation approfondie, robustesse et explicabilité (T5)

### 6.1 Protocole

Règle stricte : **tous les choix se font sur les données de développement** (entraînement et validation). Cela vaut
pour les hyperparamètres, le nombre d'époques, le seuil, la température de calibration et le modèle final. Le test
n'est lu que pour rapporter les résultats.

| Élément | Choix |
|---|---|
| Variabilité | 5 graines par configuration + **validation croisée groupée par saison** : chacune des 5 saisons de développement est retenue à tour de rôle, 3 graines, soit 15 scores par modèle |
| Incertitude | IC à 95 % par bootstrap stratifié (2 000 tirages, nombre de stress conservé) |
| Tests | bootstrap apparié sur la différence d'AUC-PR ; McNemar exact ; **Wilcoxon** sur les 15 paires pli × graine (Dietterich, 1998) |
| Calibration | ECE et diagrammes de fiabilité, avant et après mise à l'échelle de température (Guo et al., 2017) |

### 6.2 Optimisation équitable des hyperparamètres

Optuna (TPE, élagage par la médiane ; Akiba et al., 2019) avec un **budget identique de 30 essais par variante**,
déclaré avant la recherche, baselines comprises. L'objectif est l'AUC-PR de validation. L'espace couvre les taux
d'apprentissage (séparés pour les encodeurs et la fusion), le batch, le weight decay, le dropout, la dimension de
fusion, le modality dropout, le poids des pertes auxiliaires, l'initialisation des encodeurs (de zéro ou
pré-entraînés) et la stratégie de dégel.

| Variante | Meilleur essai (1 graine) | 5 graines | Hyperparamètres les plus influents (fANOVA) |
|---|---|---|---|
| image seule | 0,814 | 0,752 ± 0,050 | weight decay, lr |
| météo seule | 0,817 | 0,802 ± 0,013 | weight decay, lr de l'encodeur |
| fusion tardive | 0,899 | 0,859 ± 0,033 | weight decay |
| concaténation | 0,906 | 0,891 ± 0,011 | weight decay, modality dropout image |
| GMU | 0,898 | 0,880 ± 0,019 | modality dropout image, lr, poids auxiliaire |

La **régularisation** domine partout, ce qui est attendu avec 475 exemples. Les trois fusions choisissent des
**encodeurs pré-entraînés** (repris des modèles unimodaux). L'écart entre le meilleur essai et la moyenne sur
5 graines (−0,02 à −0,06) mesure l'optimisme d'une sélection sur une seule validation : c'est pourquoi les
comparaisons suivantes reposent sur 5 graines et sur la validation croisée.

![](../t5/hpo/concat_importance.png)
<p class="caption">Figure 5 — Importance des hyperparamètres (fANOVA) dans l'étude Optuna de la concaténation.</p>

### 6.3 Résultats : la fusion est significativement meilleure

| Modèle | AUC-PR test [IC 95 %] | ROC-AUC | ECE brute → après température | AUC-PR validation croisée |
|---|---|---|---|---|
| image seule | 0,523 ± 0,068 [0,371 ; 0,749] | 0,891 | 0,194 → 0,196 | 0,499 ± 0,192 |
| météo seule | 0,548 ± 0,204 [0,404 ; 0,709] | 0,841 | 0,180 → 0,151 | 0,563 ± 0,186 |
| fusion tardive | **0,796 ± 0,101** [0,635 ; 0,931] | 0,914 | 0,217 → 0,168 | 0,744 ± 0,104 |
| **concaténation** | 0,789 ± 0,056 [0,636 ; 0,919] | **0,922** | **0,060** → 0,088 | **0,781 ± 0,085** |
| GMU | 0,742 ± 0,058 [0,577 ; 0,885] | 0,904 | 0,079 → 0,095 | 0,767 ± 0,114 |

![](../t5/eval/cv_by_season.png)
<p class="caption">Figure 6 — Validation croisée par saison : AUC-PR sur la saison retenue (moyenne ± écart-type sur 3 graines ; trait noir : hasard).</p>

| GMU comparée à | Δ AUC-PR test [IC 95 %] | Wilcoxon, validation croisée (15 paires) |
|---|---|---|
| météo seule | **+0,194 [+0,105 ; +0,286]** | Δ médian +0,139, **p < 0,001** |
| image seule | +0,219 [+0,001 ; +0,382] | Δ médian +0,261, **p < 0,001** |
| concaténation | −0,047 [−0,108 ; +0,026] | Δ médian +0,001, p = 0,93 |
| fusion tardive | −0,054 [−0,119 ; +0,023] | Δ médian 0,000, p = 0,52 |

**Conclusions.**

1. **Le résultat négatif de T4 ne tient pas.** Dans les 5 saisons de la validation croisée, toutes les fusions
   dépassent les deux modèles unimodaux (Wilcoxon, p < 0,001). En T4, la météo seule avait profité d'une saison de
   test favorable et d'hyperparamètres par défaut. Une fois optimisée, elle varie de 0,36 à 0,80 d'une saison à
   l'autre.
2. **Les trois fusions sont statistiquement équivalentes** (tous les p > 0,1). La GMU n'apporte pas de gain mesurable
   par rapport à une concaténation.
3. **Le seuil est le maillon faible.** Les mesures sans seuil sont élevées, mais au seuil choisi sur la validation le
   rappel au test reste entre 0,23 et 0,33 : le seuil appris sur une saison à 25 % de stress est trop strict pour une
   saison à 12 %. Ce point est traité en T6 (section 7.1).

![](../t5/eval/roc_pr.png)
<p class="caption">Figure 7 — Courbes ROC et précision-rappel au test (probabilité moyenne des 5 graines).</p>

**Calibration.** La concaténation et la GMU sont bien calibrées (ECE de 0,06 à 0,08). La mise à l'échelle de
température, ajustée sur la validation, améliore les modèles mal calibrés (météo seule, fusion tardive), mais pas
ceux qui l'étaient déjà : le décalage entre saisons limite ce qu'une seule saison de validation permet de corriger.
Nous gardons pourtant la température dans le service, car elle rend comparables les probabilités des trois modes
(section 7.1).

![](../t5/eval/reliability.png)
<p class="caption">Figure 8 — Diagrammes de fiabilité au test, avant (rouge) et après (bleu) mise à l'échelle de température.</p>

**Analyse d'erreurs.** Les erreurs sont presque toutes des **stress manqués**. Elles se concentrent en début de
saison (novembre-décembre), près de la frontière du label (pluie de 32 à 49 mm, juste sous le seuil de 50 mm) et
quand l'image et la météo se contredisent (41 % d'erreurs contre 6 % sinon). Plusieurs erreurs touchent le même jour
sur plusieurs sites qui partagent la même série météo : une seule météo trompeuse produit plusieurs erreurs à la fois.

### 6.4 Ablations

Chaque ligne change un seul composant de la GMU optimisée (5 graines).

| Configuration | AUC-PR validation | AUC-PR test | Écart (test) |
|---|---|---|---|
| modèle complet (GMU) | 0,880 ± 0,019 | 0,742 ± 0,058 | — |
| sans image | 0,769 ± 0,048 | 0,649 ± 0,072 | −0,093 |
| sans météo | 0,734 ± 0,030 | 0,454 ± 0,068 | **−0,288** |
| GMU → concaténation | 0,888 ± 0,006 | 0,738 ± 0,099 | −0,004 |
| sans pertes auxiliaires | 0,879 ± 0,013 | 0,734 ± 0,084 | −0,008 |
| sans modality dropout | 0,884 ± 0,006 | 0,775 ± 0,043 | +0,033 |
| encodeurs entraînés de zéro | **0,896 ± 0,005** | 0,628 ± 0,113 | **−0,114** |
| encodeurs pré-entraînés figés | 0,874 ± 0,015 | **0,851 ± 0,026** | +0,109 |

Les deux modalités et le **pré-entraînement des encodeurs** sont indispensables. Entraîner les encodeurs de zéro donne
la meilleure validation mais le pire test : c'est un sur-apprentissage de la saison de validation. La porte, les
pertes auxiliaires et le modality dropout n'apportent rien de significatif. Les variantes qui gagnent au test
(encodeurs figés) ne gagnent pas en validation : les retenir serait une fuite. Elles donnent seulement une direction
pour la suite.

### 6.5 Robustesse

![](../t5/robustness/robustness_0.png)
<p class="caption">Figure 9 — Modalité absente à l'inférence (0 à 100 % des échantillons) : AUC-PR au test, 5 graines.</p>

| Images absentes | 0 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|
| fusion tardive | 0,796 | 0,516 | 0,389 | 0,319 |
| concaténation | 0,789 | 0,649 | 0,533 | 0,252 |
| GMU | 0,742 | 0,604 | 0,536 | **0,469** |
| météo seule (référence) | 0,548 | 0,548 | 0,548 | 0,548 |

C'est le cas réaliste du projet. La GMU se dégrade le plus doucement, mais **aucune fusion ne remplace un vrai
modèle météo** quand l'image manque. D'où la décision de déploiement : basculer vers le modèle météo seule quand
l'image est absente ou rejetée.

Les autres tests (bruit, flou, occlusion de l'image ; bruit, valeurs aberrantes, jours manquants de la météo) montrent
une dégradation monotone avec la météo corrompue, à laquelle la GMU est la plus sensible. L'API filtre donc les
valeurs hors bornes physiques. Enfin, si l'on associe une image à la météo d'un autre échantillon, **aucune fusion ne
détecte l'incohérence** : la confiance et la porte ne changent pas. Un contrôle de cohérence doit donc se faire en
amont du modèle.

![](../t5/robustness/robustness_2.png)
<p class="caption">Figure 10 — Corruptions de la météo : bruit gaussien, valeurs aberrantes (± 5 écarts-types), derniers jours manquants.</p>

![](../t5/robustness/mismatch.png)
<p class="caption">Figure 11 — Image et météo de deux échantillons différents : quelle modalité le modèle suit-il ?</p>

**Décalage géographique.** Entraîné sur une région et testé sur l'autre, un modèle transfère bien de Béja vers
Jendouba (ROC-AUC de 0,75 à 0,98) mais mal dans l'autre sens (de 0,82 à 0,62). Béja n'a que 4 cas de stress au test :
le résultat est indicatif, mais il justifie de suivre la performance par région en production.

### 6.6 Explicabilité

**Contribution des modalités.** Avec deux modalités, la valeur de Shapley se calcule exactement à partir des quatre
combinaisons « présente / absente », en remplaçant la modalité absente par le jeton appris.

| Fusion | \|φ image\| | \|φ météo\| | Part de la météo | Projection additive EMAP (AUC-PR) |
|---|---|---|---|---|
| fusion tardive | 1,15 | 1,75 | 60 % | 0,821 (modèle 0,796) |
| concaténation | 2,59 | 4,51 | 63 % | 0,746 (modèle 0,789) |
| GMU | 1,60 | 2,48 | 61 % | **0,553** (modèle 0,742) |

![](../t5/xai/shapley.png)
<p class="caption">Figure 12 — Valeurs de Shapley moyennes (valeur absolue) par classe pour les trois fusions.</p>

La météo porte environ 60 % de la décision, ce qui est cohérent avec un label qui contient la pluie. L'image garde
environ 40 %. La projection EMAP (Hessel et Lee, 2020) montre que la concaténation et la fusion tardive se comportent
comme une **somme** de contributions indépendantes. La GMU est la seule à exploiter de vraies interactions, sans gain
de performance.

**Dans chaque modalité** (Integrated Gradients, Grad-CAM, occlusion, permutation), le modèle s'appuie sur **swir22**,
le red-edge et le proche infrarouge pour l'image, et sur la **pluie** et l'**humidité du sol de surface** pour la
météo. Ce sont des variables agronomiquement pertinentes. swir22 est la seule bande SWIR restante après le retrait
anti-fuite de swir16.

![](../t5/xai/importance.png)
<p class="caption">Figure 13 — Importance moyenne (|IG|) par canal image, par variable météo et par jour de la fenêtre.</p>

**Fiabilité des explications.**

- **Fidélité** (courbes de suppression et d'insertion) : IG est plus fidèle qu'un ordre aléatoire dans les deux
  modalités.
- **Test de randomisation en cascade** (Adebayo et al., 2018) : Grad-CAM et IG météo le réussissent. IG image ne le
  réussit qu'en partie : sa carte reste corrélée à 0,52 avec celle d'un modèle aux poids détruits, car « gradient ×
  entrée » hérite de la structure de l'image.

Les cartes IG image doivent donc être lues avec prudence. Les importances par bande sont plus fiables.

![](../t5/xai/gallery.png)
<p class="caption">Figure 14 — Galerie (GMU, test) : vrais positifs, vrais négatifs et faux négatifs. De gauche à droite : image RGB, NDVI, IG image, Grad-CAM, IG météo (jours × variables, pluie en noir).</p>

**Lecture de la galerie.** Pour un vrai positif (Jendouba, 3 décembre 2024, 31 mm de pluie), les deux modalités
poussent vers le stress. Pour un vrai négatif (160 mm), la météo suffit et la porte ferme presque l'image. Le faux
négatif typique (Béja, 13 décembre 2024) est un cas limite : l'image pousse vers le stress, mais la météo, avec 48 mm
de pluie, à 2 mm du seuil de la règle, l'emporte.

![](../t5/xai/fidelity.png)
<p class="caption">Figure 15 — Courbes de suppression (traits pleins) et d'insertion (pointillés) des attributions, image et météo.</p>

### 6.7 Choix du modèle final

Critères déclarés avant les résultats, sans le test :

1. éligibilité au CPU : latence p95 ≤ 50 ms et taille ≤ 5 Mo ;
2. AUC-PR de la validation croisée ;
3. en cas d'égalité (écart ≤ 0,02), score de robustesse sur la validation.

Tous les modèles sont éligibles (moins de 8 ms, moins de 1 Mo). La concaténation (0,781) et la GMU (0,767) sont à
égalité, et la **concaténation** est plus robuste (0,837 contre 0,825) : c'est le **modèle final**, graine 42
(validation 0,906). La GMU, choisie en T3 pour son interprétabilité, reste un outil d'analyse. La quantification int8
a été testée (−20 % de taille, performance identique), mais le modèle étant déjà petit, la version float32 est gardée.

## 7. Déploiement, monitoring et réentraînement (T6)

L'objectif de T6 est de faire passer le modèle de l'état d'expérience à celui de **service utilisable et surveillé**,
sans rompre la traçabilité construite depuis T2. Les références méthodologiques sont Breck et al. (2017) pour les
tests de mise en production, Paleyes et al. (2022) pour les difficultés de déploiement, et Rabanser et al. (2019)
pour la détection de dérive.

### 7.1 Packaging du modèle (partie A)

**Format.** Le modèle est exporté en **ONNX** (opset 17) et exécuté par ONNX Runtime. L'image de l'API n'a donc pas
besoin de PyTorch (image de 617 Mo, alors que PyTorch seul pèse plus d'1 Go installé). Un seul graphe ONNX contient le modèle de concaténation
**et** le modèle de repli météo seule. Il calcule les deux en une passe et rend aussi les embeddings utiles au
monitoring (0,62 Mo).

| Image | Météo | Mode | Modèle utilisé |
|---|---|---|---|
| valide | présente | `fusion` | concaténation |
| valide | absente | `image_seule` | concaténation, jeton appris à la place de la météo |
| absente ou rejetée (nuages > 30 %, sans données > 5 %) | présente | `meteo_seule` | modèle météo seule (T5) |
| absente | absente | — | erreur 422 |

Ce routage applique la conclusion de T5 (section 6.5) : quand l'image manque, un vrai modèle météo fait mieux que
la fusion privée d'image.

**Non-régression.** Pour les quatre combinaisons de présence, sur la validation et le test, l'écart maximal entre les
logits ONNX Runtime et PyTorch est de **2,9 × 10⁻⁶** (tolérance 10⁻⁴). Le test est rejoué en CI.

**Seuil de décision.** C'est la correction principale par rapport à T5. Le seuil de T5 (0,954, F1 maximal sur la
validation) donnait un **rappel nul** au test. Nous avons déclaré une nouvelle règle avant de lire le test : pour
chaque mode, le plus grand seuil qui garde un rappel ≥ 0,8 **sur la validation**, avec une température de calibration
propre à chaque mode. Le test sert seulement à vérifier.

| Mode | Température | Seuil | Rappel validation | AUC-PR test | Rappel test | Précision test | F1 test |
|---|---|---|---|---|---|---|---|
| fusion | 2,11 | 0,330 | 0,82 | 0,828 | **0,75** | 0,86 | **0,80** |
| image seule | 2,03 | 0,681 | 0,82 | 0,666 | 0,88 | 0,42 | 0,57 |
| météo seule | 2,51 | 0,715 | 0,82 | 0,795 | 0,31 | 1,00 | 0,48 |

En mode fusion, le modèle détecte maintenant 12 des 16 stress du test, avec 2 fausses alertes. Le repli météo reste
prudent (rappel 0,31) : son seuil, calé sur la validation, se transpose mal à la saison de test, comme celui de T5.

**Registre.** Le paquet (ONNX, configuration, référence de dérive, fiche modèle) est enregistré dans le registre
MLflow `projet7-stress-hydrique`. Chaque version porte en tags le **commit Git**, l'empreinte de `dvc.lock` et
l'empreinte des données (`data/processed/samples` et `splits`). L'API télécharge le modèle **par son alias**
(`champion`) au démarrage, et vérifie l'alias toutes les 60 secondes : une promotion est prise en compte sans
redémarrage, ce qu'un test vérifie. État du registre à la fin du projet : v1 (PyTorch, T5), v2 (première version
ONNX), v4 (ONNX, alias `precedent`), **v6 (ONNX, `champion`, enregistrée depuis un commit propre)**, v3, v5 et v7
(challengers réentraînés, non promus).

**Cohérence entraînement / inférence.** Voir la section 3.3 : même code, écart nul sur les 720 échantillons.

### 7.2 API d'inférence (partie B)

| Point d'accès | Rôle |
|---|---|
| `POST /predict` | patch Sentinel-2 (`.npz` : bandes en DN, couche SCL, noms des bandes) et/ou série météo (`.csv`, au moins 30 jours) et date ; rend la prédiction, la probabilité, la confiance, le mode, les modalités utilisées et manquantes, la version du modèle, la latence et des avertissements |
| `POST /explain` | valeurs de Shapley exactes des deux modalités, importance des variables météo et des fenêtres de 5 jours, importance des canaux, carte d'occlusion 8 × 8 |
| `POST /feedback` | label réel reçu plus tard pour une prédiction (identifiant aléatoire) |
| `GET /health` | état du service et du modèle chargé (503 si aucun modèle) |
| `GET /model-info` | nom, version, alias, date d'entraînement, d'empaquetage et d'enregistrement, commit Git, version des données, seuils et métriques de référence par mode, lien vers la fiche modèle |
| `GET /model-card`, `GET /metrics` | fiche modèle ; métriques Prometheus |

Réponses réelles de `/predict` pour un échantillon en stress du test (`ui/examples/stress_1`), avec les deux
modalités puis sans l'image :

```json
{"prediction": "stress", "confidence": 0.6928, "probability_stress": 0.6928, "threshold": 0.3302,
 "modalities_used": ["image", "meteo"], "missing_modalities": [], "mode": "fusion", "warnings": [],
 "model_version": "projet7-stress-hydrique:6", "request_id": "34fe9ec8…", "latency_ms": 14.86}

{"prediction": "stress", "confidence": 0.7264, "probability_stress": 0.7264, "threshold": 0.7154,
 "modalities_used": ["meteo"], "missing_modalities": ["image"], "mode": "meteo_seule",
 "warnings": ["mode dégradé « meteo_seule » : AUC-PR de référence au test 0.79 (contre 0.83 avec les deux modalités)"],
 "model_version": "projet7-stress-hydrique:6", "request_id": "d4f80a7e…", "latency_ms": 23.88}
```

La confiance est la probabilité calibrée de la classe prédite. Le seuil dépend du mode, et la réponse le rend.

![](figures/swagger.png)
<p class="caption">Figure 16 — Documentation interactive de l'API (OpenAPI, générée par FastAPI).</p>

**Validation des entrées** (Pydantic) : taille maximale des fichiers (413), format `.npz` avec les clés et bandes
attendues, patch 64 × 64 en entiers, au moins 30 jours de météo, bornes physiques par variable (par exemple pluie
entre 0 et 500 mm, humidité relative entre 0 et 100 %). Une erreur rend un code 422 qui nomme le champ et la règle
violée. Les valeurs manquantes isolées de la météo sont interpolées par la même fonction qu'à l'entraînement, avec un
avertissement.

**Tests** (pytest et client de test FastAPI, 16 tests propres à T6) : cas nominal, image absente, image nuageuse
rejetée, météo absente, aucune modalité, entrées invalides (format, forme du patch, colonnes manquantes, variable
hors bornes, moins de 30 jours, fichier trop gros, date mal formée), efficacité des valeurs de Shapley (leur somme égale l'écart au modèle sans entrée), journal
minimisé, promotion à chaud, statistiques de dérive et rattachement des labels différés.

**Performances** (script `src/monitoring/load_test.py`, 300 requêtes `/predict` image + météo, un processus
uvicorn, sur notre poste) :

| Clients simultanés | Débit | Latence client p50 / p95 | Latence serveur p50 / p95 | Erreurs |
|---|---|---|---|---|
| 1 | 23,5 req/s | 39 / 60 ms | 29 / 32 ms | 0 |
| 4 | 29,1 req/s | 135 / 146 ms | 29 / 32 ms | 0 |
| 8 | 29,1 req/s | 273 / 306 ms | 29 / 32 ms | 0 |

Le temps serveur (environ 30 ms) est dominé par le décodage et le prétraitement des fichiers ; l'inférence ONNX
elle-même prend 2,8 ms (p50, un thread ; p95 3,8 ms), fusion et repli compris. Avec un seul processus, le débit plafonne vers 29 requêtes par seconde, et la latence
client croît avec la file d'attente. C'est largement suffisant pour l'usage visé (quelques centaines de parcelles par
passage satellite, tous les 5 jours). Le service passerait à l'échelle en ajoutant des processus uvicorn.

**Interface.** Une application Streamlit appelle l'API (elle ne charge pas le modèle elle-même). Elle propose des
exemples du test (stress, sain, nuageux) ou le dépôt de fichiers, permet de retirer une modalité ou d'assombrir
l'image, affiche la réponse, les explications (Shapley, variables, canaux, carte d'occlusion) et des boutons de
retour. Un onglet envoie un flux dérivé pour la démonstration du monitoring.

![](figures/interface.png)
<p class="caption">Figure 17 — Interface Streamlit : prédiction et explication d'un échantillon en stress (mode fusion, confiance 69 %). La latence de 184 ms est celle de /explain, qui exécute une quarantaine de passes du modèle.</p>

### 7.3 Conteneurisation et CI/CD (partie C)

**Images.** Un Dockerfile multi-étapes (`python:3.9-slim-bookworm`) installe les dépendances figées dans un
environnement virtuel, puis ne copie que cet environnement et le code dans l'image finale, exécutée par un
**utilisateur non root** (uid 10001), avec un `HEALTHCHECK`. Trois images : `api` (FastAPI, ONNX Runtime, client
MLflow), `monitor` (calcul de la dérive) et `ui` (Streamlit).

**Orchestration.** `docker compose up` lance sept services :

| Service | Port | Rôle |
|---|---|---|
| `mlflow` | 5000 | suivi et registre, artefacts servis |
| `register` | — | au premier démarrage, enregistre le paquet comme `champion` si le registre est vide |
| `api` | 8000 | inférence |
| `ui` | 8501 | interface de démonstration |
| `monitor` | 8001 | dérive par période, jauges Prometheus |
| `prometheus` | 9090 | collecte et règles d'alerte |
| `grafana` | 3000 | tableau de bord provisionné |

**CI/CD** (GitHub Actions) :

1. lint, tests, pipeline DVC réduit de la collecte au scénario de dérive, test de cohérence ;
2. construction des trois images, démarrage de `mlflow`, `register` et `api`, puis **test de l'image** : `/health`,
   `/predict` nominal, image absente (mode `meteo_seule` attendu), requête vide (422 attendu), `/metrics` ;
3. sur `main` et sur les tags `v*` : publication des images sur **GitHub Container Registry** ;
4. sur un tag `v*` : **release** avec une archive de déploiement (compose, configuration, paquet du modèle,
   `deploy.sh`, qui tire les images et relance la pile).

**Cible de déploiement : machine locale ou serveur de l'université.** Le modèle est petit (0,6 Mo) et tourne sur
CPU, ce qui permettrait un hébergement gratuit de type Hugging Face Spaces. Mais le système complet compte sept
conteneurs, dont un registre et une pile de surveillance qui ont besoin de volumes persistants. Les offres gratuites
n'acceptent qu'un conteneur et perdent leurs fichiers au redémarrage : on perdrait le registre, le journal et donc
le monitoring. Une machine unique avec Docker (quelques cœurs et 4 Go de mémoire devraient suffire) garde la pile entière et les
données en local, ce qui facilite aussi le respect de la loi 2004-63 (section 8.4).

### 7.4 Monitoring (partie D.1 et D.2)

**Surveillance technique.** L'API expose des métriques Prometheus : requêtes par point d'accès et par code, latence
(histogramme), prédictions par mode et par classe, modalités manquantes par cause, distribution des probabilités,
version chargée, rechargements, ainsi que le CPU et la mémoire du processus. Le tableau Grafana « Projet 7 » compte
22 panneaux en deux parties, service et modèle. Neuf règles d'alerte couvrent le service (API indisponible, plus de
5 % d'erreurs 5xx, latence p95 > 250 ms, modèle non chargé) et le modèle (dérive image, météo, prédictions, images
manquantes, performance).

**Surveillance du modèle.** Le service `monitor` lit le journal minimisé et calcule, par période de 40 prédictions,
des statistiques comparées à une **référence issue de l'entraînement** (embeddings image, moyennes des canaux et de
la météo du train ; probabilités de la validation) :

| Modalité / aspect | Statistique | Seuil d'alerte |
|---|---|---|
| image (contenu) | **MMD²** entre embeddings image (noyau RBF, Gretton et al., 2012), p-valeur par permutation | > 0,086 |
| image (luminosité) | écart de la moyenne des réflectances normalisées | hors [−0,13 ; +0,26] |
| météo | statistique de **Kolmogorov-Smirnov** maximale sur les 9 variables | > 0,50 |
| prédictions | **PSI** de la distribution des probabilités ; taux de stress prédit | > 1,13 |
| modalités manquantes | taux d'images absentes ou rejetées | > 50 % |
| performance réelle | rappel, précision, AUC-PR sur les 3 dernières périodes étiquetées | rappel < 0,5 |

**Justification des seuils.** Un test statistique classique échoue ici : chaque nouvelle saison diffère de
l'entraînement (pluie, prévalence), donc les p-valeurs KS ou MMD seraient presque toujours significatives et
l'alerte permanente. Nous fixons donc chaque seuil au **quantile 99 %** de la statistique calculée sur 300 périodes de
40 échantillons tirées de la **saison de validation**, une saison normale jamais vue à l'entraînement : cette
saison ne dépasse le seuil que dans 1 % des périodes. La vérification ci-dessous mesure ce qu'il en est sur une
autre saison. Une alerte exige de plus **deux périodes
consécutives** au-delà du seuil, ce qui ramène le taux de fausses alertes à environ 1 pour 10 000 périodes si les
périodes étaient indépendantes.

![](figures/calibration.png)
<p class="caption">Figure 18 — Distribution de chaque statistique sur 300 périodes de 40 requêtes : saison de validation (gris, qui fixe le seuil en tirets) et saison de test sans dérive (bleu) ; traits orange : périodes assombries du scénario.</p>

**Vérification sur une saison jamais vue.** La saison de test, sans dérive, mesure le taux de fausses alertes d'une
nouvelle saison normale :

| Statistique | Périodes au-delà du seuil, validation | Périodes au-delà du seuil, test sans dérive | Lecture |
|---|---|---|---|
| luminosité de l'image | 2,3 % | **0,3 %** | fiable : insensible à la saison, très sensible à l'assombrissement |
| MMD² image | 3,7 % | 18 % | sensible au contenu des images d'une nouvelle saison ; avec la règle des 2 périodes, environ 3 % de fausses alertes |
| KS météo | 3,3 % | 5 % | acceptable |
| PSI des prédictions | 1,7 % | **100 %** | inutilisable d'une saison à l'autre : il détecte le changement de prévalence (section 7.5) |

Les taux de la validation dépassent un peu 1 % car ces périodes sont tirées indépendamment de celles qui ont servi au
calibrage. Le tableau justifie l'usage que nous faisons des alertes : la **luminosité** et le **MMD²** déclenchent
le réentraînement ; le PSI reste un indicateur à lire, pas un déclencheur.

Nous avons préféré implémenter ces statistiques (environ 250 lignes, testées) plutôt qu'Evidently, l'outil suggéré.
Les embeddings et le MMD ne relèvent pas de ses rapports tabulaires standard, et ses dépendances alourdissaient
l'image du service de monitoring.

### 7.5 Scénario de dérive et réentraînement (partie D.3)

**Scénario.** Un flux de 12 périodes de 40 requêtes rejoue la saison de test à travers la vraie API, avec le vrai
modèle chargé depuis le registre. À partir de la période P04, les images sont **progressivement assombries** : les
valeurs DN sont multipliées par un facteur qui baisse de 8 % par période, jusqu'à 0,4. Cela imite un capteur qui
vieillit ou une correction atmosphérique modifiée. Les labels de retour arrivent avec une période de retard.

![](../t6/scenario/derive.png)
<p class="caption">Figure 19 — Scénario de dérive : statistiques par période (tirets : seuils ; zones rouges : alertes).</p>

| | P00-P03 (normal) | P04 | P05 | P06-P11 |
|---|---|---|---|---|
| facteur de luminosité | 1 | 0,92 | 0,84 | 0,76 → 0,40 |
| écart de luminosité | −0,12 à +0,11 | −0,09 | **−0,31** | −0,53 → −1,34 |
| MMD² image | 0,00 à 0,10 | 0,10 | 0,05 | 0,06 à 0,28 |
| alerte image | non | non | **oui** | oui |
| AUC-PR réelle (3 périodes) | 0,78 à 0,87 | 0,86 | 0,73 | 0,75 à 1,00 |

**Ce que montre le scénario.**

1. **La dérive est détectée vite.** L'alerte image se déclenche en P05, une période après le début de
   l'assombrissement. La luminosité est la statistique la plus sensible. Le MMD² des embeddings, plus bruité sur
   40 exemples, confirme ensuite (5 périodes sur 6 au-dessus du seuil à partir de P06).
2. **La performance ne se dégrade pas.** Pendant la dérive (P04-P11), le rappel reste entre 0,63 et 1,00 et l'AUC-PR entre 0,73 et 1,00. Le
   modèle est robuste à cet assombrissement : le NDVI, rapport de bandes, n'en dépend pas, et la météo porte 60 % de
   la décision. **Une dérive des entrées n'implique pas une baisse de performance**, d'où l'intérêt de surveiller les
   deux.
3. **Deux alertes sont des faux positifs utiles à discuter.**
   - L'alerte **météo** de P05 vient de deux périodes à la limite du seuil (KS de 0,53 et 0,51), alors que la météo
     n'est pas modifiée.
   - L'alerte **prédictions** (PSI) est active dès P01. Elle signale un vrai changement : la saison de test a deux
     fois moins de stress que la validation (12 % contre 25 %), donc les probabilités sont plus basses. C'est la
     dérive saisonnière qui avait mis en échec le seuil de T5. Mais calibré sur une seule saison, ce PSI ne
     distingue pas une saison sèche d'une panne. En production, nous le recalibrerions sur les premières semaines
     de chaque saison.

**Le même scénario contre la pile Docker.** Nous avons rejoué le flux contre les conteneurs
(`python -m src.monitoring.scenario --url http://localhost:8000`). C'est alors le service `monitor` qui calcule
les statistiques, à partir du journal partagé avec l'API. Il trouve les mêmes valeurs par période (écart de
luminosité −0,31 en P05, −1,34 en P11). Prometheus collecte les jauges et Grafana affiche les alertes image et
prédictions actives, sans alerte météo, avec une performance réelle intacte (AUC-PR 0,91, rappel 0,86 sur les trois
dernières périodes étiquetées).

![](figures/grafana.png)
<p class="caption">Figure 20 — Tableau de bord Grafana après le scénario rejoué contre la pile Docker : en haut le service (requêtes, erreurs, latence, ressources), en bas le modèle (alertes et statistiques de dérive, seuils en tirets, performance réelle). Le service publie la dernière période évaluée : le flux de 12 périodes, envoyé en 30 secondes, apparaît comme un saut.</p>

**Boucle de réentraînement.** L'alerte image déclenche l'étape DVC `t6_retrain` :

1. **nouvelles données** : les échantillons d'entraînement, assombris avec un facteur tiré entre 0,4 et 1, comme les
   images reçues en production ;
2. **entraînement** : ajustement fin du champion pendant 15 époques (AdamW, lr 3 × 10⁻⁴), dans le pipeline DVC et
   tracé dans MLflow ;
3. **comparaison** sur deux références tirées de la saison de validation : d'origine, et assombrie (facteur 0,6,
   les conditions actuelles) ;
4. **promotion** si le challenger gagne au moins 0,02 d'AUC-PR sur la référence assombrie sans perdre plus de 0,02
   sur la référence d'origine. Les critères sont déclarés dans `params.yaml` avant l'expérience. Le challenger est
   toujours enregistré (alias `challenger`) ; s'il est promu, il prend l'alias `champion` et l'ancienne version
   l'alias `precedent`.

| AUC-PR | validation d'origine | validation assombrie | test d'origine (information) | test assombri (information) |
|---|---|---|---|---|
| champion (v6) | **0,906** | **0,899** | 0,828 | 0,835 |
| challenger (v7) | 0,880 | 0,872 | 0,849 | 0,831 |

Le challenger perd 0,028 sur la référence assombrie : **pas de promotion**. C'est la bonne décision. Le champion
n'était pas dégradé par la dérive (point 2), et un ajustement fin sur 475 exemples coûte un peu de performance. La
boucle a donc fonctionné comme un garde-fou : elle a refusé de remplacer un bon modèle par un moins bon, malgré
l'alerte. La promotion elle-même (déplacement de l'alias et rechargement à chaud par l'API) est vérifiée par les
tests.

## 8. IA responsable : risques, biais, données personnelles

La documentation détaillée est dans `docs/IA_RESPONSABLE.md`. Nous en reprenons l'essentiel.

### 8.1 Usage prévu et usages abusifs

L'outil **signale un risque** de stress à un agronome ou à un conseiller agricole, pour prioriser ses visites. Il
n'est **pas validé pour une décision agronomique** : le label est une règle, pas une mesure de terrain.

| Usage abusif ou hors domaine | Risque | Garde-fou |
|---|---|---|
| décider seul d'irriguer ou non | le label n'est pas le stress physiologique réel | l'API rend une probabilité, le mode utilisé et des avertissements ; humain dans la boucle |
| contrôler ou sanctionner un agriculteur (subvention, assurance, quota d'eau) | erreurs fréquentes à l'échelle d'une parcelle (16 cas de stress au test) | usage exclu par la fiche modèle ; aucun identifiant de parcelle ni d'exploitant dans l'API |
| autres régions, cultures, saisons ou capteurs | hors distribution (12 sites, novembre → mai, Sentinel-2 L2A) | bornes physiques des entrées (erreur 422) ; surveillance de la dérive |
| lire une explication comme une cause | Shapley et IG décrivent le modèle, pas l'agronomie | mention dans l'interface et la documentation |

### 8.2 Biais identifiés

- **Label construit** contenant la pluie : le modèle apprend la règle et favorise la météo (60 % des contributions).
- **Jours clairs seulement** à l'entraînement : en production, une image nuageuse fait passer au repli météo, moins
  précis (rappel test de 0,31 contre 0,75).
- **Région** : au test, pour la graine déployée, l'AUC-PR est de 0,14 à Béja (4 cas de stress) et de 1,00 à
  Jendouba (12 cas). Les effectifs sont trop faibles pour conclure, mais le monitoring par région devra suivre cet
  écart. Le transfert d'une région à l'autre est asymétrique (rapport T5, partie D).
- **Météo grossière** : deux parcelles voisines reçoivent la même série, donc les mêmes erreurs.
- **Saisons** : les seuils sont fixés sur une seule saison de validation.

### 8.3 Conséquences d'une erreur

| Erreur | Conséquence | Choix fait |
|---|---|---|
| stress manqué (faux négatif) | intervention tardive, perte de rendement | coût jugé le plus élevé : seuil fixé pour un rappel ≥ 0,8 sur la validation |
| fausse alerte (faux positif) | visite ou irrigation inutile, perte de confiance | précision mesurée (0,86 au test en mode fusion) et suivie en production avec les labels différés |
| mode dégradé silencieux | l'utilisateur croit à une prédiction image + météo | la réponse indique toujours le mode et les modalités utilisées, avec un avertissement chiffré |
| dérive non détectée | dégradation progressive | alertes par modalité, boucle challenger / champion, retour arrière par l'alias `precedent` |

### 8.4 Données personnelles

**Ce que le système traite.** Les images à 10 m et la météo ne sont pas des données personnelles en soi. Le risque
vient de la **ré-identification** : les coordonnées ou l'identifiant d'une parcelle, croisés avec le cadastre ou un
registre agricole, désignent un exploitant. L'adresse IP du client est aussi une donnée personnelle.

**Mesures.**

- **Minimisation** : le journal des prédictions ne contient ni l'image brute, ni des coordonnées, ni l'identifiant
  d'une parcelle, ni l'adresse IP. Il garde un identifiant aléatoire, la période, la version, le mode, la
  probabilité, la latence, la fraction nuageuse, des moyennes et un embedding de 64 nombres, ce qui suffit au
  monitoring. Un test vérifie la liste fermée des champs. Le journal d'accès d'uvicorn, qui contiendrait l'IP, est
  désactivé.
- **Conservation limitée** à 90 jours, avec une purge au démarrage puis chaque jour.
- **Finalité unique** : surveiller la dérive et la performance.
- **Sécurité** : conteneurs sans privilèges root ; seuls l'API et l'interface ont vocation à être exposées.

**Cadre légal.** La loi organique tunisienne n° 2004-63 impose une **déclaration préalable** à l'INPDP pour tout
traitement de données personnelles, et une autorisation pour les données sensibles et les transferts à l'étranger.
Ses principes (finalité déterminée, données adéquates et non excessives, durée limitée, droits d'accès, de
rectification et d'opposition) rejoignent ceux du RGPD. Le RGPD ne demande pas de déclaration mais un principe de
responsabilité (registre, analyse d'impact si le risque est élevé) et des droits plus étendus : effacement,
portabilité, et pas de décision produisant des effets juridiques fondée uniquement sur un traitement automatisé
(article 22). Dans notre configuration, le service ne reçoit aucune donnée nominative. Un déploiement réel qui
recevrait des identifiants de parcelle devrait être déclaré à l'INPDP, hébergé en Tunisie (ou faire l'objet d'une
autorisation de transfert) et garder un humain dans la décision.

## 9. Bilan critique, limites, perspectives

### 9.1 Ce qui a fonctionné

- **La chaîne est reproductible de bout en bout.** Un tiers peut cloner le dépôt, récupérer les données par
  `dvc pull`, rejouer chaque tâche par `dvc repro` et relancer le service par `docker compose up`. La CI rejoue le
  même pipeline en réduit à chaque push.
- **La rigueur du protocole a changé la conclusion.** Sans la validation croisée par saison et les tests appariés,
  nous aurions conclu en T4 que la fusion était inutile. C'est l'enseignement principal du projet : sur peu de
  données et une seule saison de test, une comparaison de modèles peut s'inverser.
- **Le choix final est plus simple que le choix initial.** La GMU, retenue en T3 pour des raisons qualitatives, ne
  bat pas une concaténation. Nous avons gardé le modèle le plus simple parmi les équivalents.
- **Le déploiement traite les problèmes identifiés en T5** : seuil recalibré pour le rappel, repli météo quand
  l'image manque, filtrage des entrées aberrantes, surveillance de la dérive saisonnière.

**Synthèse des décisions et de ce qui les justifie.**

| Décision | Justification mesurée | Section |
|---|---|---|
| retirer nir08 et swir16 de l'entrée | ces bandes définissent le label (fuite) ; contrôle automatique | 2.4 |
| découper par saison | évaluer le transfert vers une saison future, comme en production | 2.4 |
| comparer des fusions simples avant la GMU | les trois fusions sont équivalentes (p > 0,1) | 6.3 |
| budget d'optimisation identique pour toutes les variantes | sans cela, la météo seule paraissait meilleure (T4) | 6.2 |
| retenir la concaténation | meilleure validation croisée, plus robuste à égalité | 6.7 |
| repli météo seule si l'image manque | aucune fusion ne remplace un vrai modèle météo (0,25 contre 0,55) | 6.5 |
| seuil choisi pour un rappel ≥ 0,8 sur la validation | le seuil F1 donnait un rappel nul au test ; rappel de 0,75 ensuite | 7.1 |
| ONNX et une image sans PyTorch | sorties identiques à 3 × 10⁻⁶, image de 617 Mo | 7.1 |
| seuils de dérive calibrés sur une saison normale | un test brut alerterait en permanence | 7.4 |
| ne pas promouvoir le challenger | −0,028 sur la référence dérivée | 7.5 |

### 9.2 Limites

1. **Le label n'est pas une vérité terrain.** Toutes les performances mesurent la capacité à reproduire une règle
   NDMI + pluie. C'est la limite la plus importante, et elle est structurelle.
2. **Peu de données** : 720 échantillons et 16 stress au test. Les intervalles de confiance sont larges
   (AUC-PR [0,64 ; 0,92]).
3. **Météo à 50 km** : environ 4 séries distinctes pour 12 sites.
4. **Seuils calibrés sur une saison.** Le seuil de décision et les seuils de dérive viennent de la seule saison de
   validation. Le PSI des prédictions signale la nouvelle saison dès la première période (section 7.4).
5. **Dérive simulée.** Le scénario assombrit les images artificiellement et les labels de retour viennent du jeu de
   test. Les seuils d'alerte n'ont pas été validés sur une vraie dérive.
6. **Déploiement non testé en conditions réelles d'usage** : pas d'utilisateurs, pas d'évaluation par des agronomes.
   La pile Docker complète tourne sur un poste de développement (les sept services, scénario de dérive rejoué
   contre elle), mais pas sur un serveur ni sous une charge durable.

### 9.3 Perspectives

- **Données** : plus de sites et de saisons ; un label partiellement validé sur le terrain, ou dérivé d'un indice
  indépendant de la pluie, pour casser l'avantage mécanique de la météo ; ERA5-Land (9 km) à la place de NASA POWER.
- **Modèle** : encodeurs pré-entraînés sur de grands corpus Sentinel-2 (modèles de fondation de télédétection), qui
  prolongent le résultat des ablations (le pré-entraînement est le levier principal) ; séries d'images plutôt qu'une
  seule date.
- **Exploitation** : recalibrer le seuil en début de chaque saison avec les premiers retours ; suivre la performance
  par région ; ajouter un contrôle de cohérence image / météo (date, site) en amont du modèle.

### 9.4 Répartition du travail dans le binôme

Le projet a été mené conjointement par Mohamed Ali Chihi et Rami Boukchim : les deux membres du binôme ont travaillé
sur l'ensemble des tâches T1 à T6 (collecte, pipeline, modèles, évaluation, service, monitoring, rapport, soutenance).


<div class="pagebreak"></div>

## Annexe A — Fiche modèle (model card)


Version : registre MLflow `projet7-stress-hydrique` v1 (alias `champion`), graine 42, tag Git `task5`, données = `dvc.lock` du même commit.

### Usage prévu

Signaler, pour une parcelle céréalière du nord-ouest tunisien (Béja, Jendouba), un risque de stress hydrique à une date de passage Sentinel-2 (saison novembre → mai), à partir du patch image 640 m × 640 m et des 30 jours de météo / humidité du sol qui précèdent. Outil d'aide à la surveillance et d'enseignement ; **non validé pour une décision agronomique** (le label est une règle, pas une mesure de terrain). Hors domaine : autres régions, autres cultures, été, images non Sentinel-2 L2A.

### Données

Sentinel-2 L2A (Earth Search), NASA POWER, ESA WorldCover (voir `data/DATA_CARD.md`). 720 échantillons (12 sites, 2019-2025) ; entraînement 2019-2023 (475), validation 2023-24 (111), test 2024-25 (134, 16 stress). Label : NDMI < 40ᵉ percentile du mois ET pluie 30 j < 50 mm.

### Modèle

Variante `concat` (image + meteo), 136 035 paramètres, 0.53 Mo, latence CPU 1 thread p50 4.3 ms / p95 5.1 ms. Hyperparamètres : recherche Optuna (voir `reports/t5/hpo/concat_best.json`). Seuil de décision 0.954 (choisi sur la validation) ; probabilités calibrées par une température 2.11.

### Performances (test 2024-25, jamais utilisé pour les choix)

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

### Robustesse

Score de robustesse (50 % de modalité absente + corruptions moyennes) : test 0.679 (propre : 0.789). Détails : `reports/t5/robustness/robustness.md`.

### Limites, risques et biais

- Label construit (NDMI + pluie), sans vérité terrain ; la pluie entre dans le label, ce qui favorise la météo.
- Météo NASA POWER à maille ≈ 50 km : environ 4 séries distinctes pour 12 sites.
- Peu de données : 16 cas de stress au test ; les scores varient fortement d'une saison à l'autre (validation croisée), et d'une graine à l'autre.
- Images nuageuses (31 %) exclues à la collecte : le modèle n'a vu que des jours clairs.
- Risque d'usage : une fausse alerte peut entraîner une irrigation inutile, un stress manqué une perte de rendement ; garder un humain dans la boucle et surveiller la dérive des saisons (T6).

### Déploiement et surveillance (T6)

- **Format servi** : ONNX (opset 17), exécuté par ONNX Runtime sans PyTorch ; non-régression contre PyTorch : écart max des logits 2.9e-06 (tolérance 1e-04).
- **Traçabilité** : registre MLflow `projet7-stress-hydrique`, alias `champion` ; commit Git `b1b69231c6`, empreinte de `dvc.lock` `e2affa22e4` (tags de la version dans le registre).
- **Modalité manquante** : météo absente -> même modèle avec le jeton appris ; image absente ou rejetée (nuages, sans données) -> repli `meteo_only` (graine 42). La réponse indique toujours les modalités utilisées.
- **Seuil de décision** : remplace le seuil de T5 (0,954, rappel nul au test). Par mode, plus grand seuil gardant un rappel ≥ 0.8 **sur la validation** ; le test ne sert qu'à le vérifier.

| mode | température | seuil | rappel val | AUC-PR test | rappel test | précision test |
|---|---|---|---|---|---|---|
| fusion | 2.11 | 0.330 | 0.82 | 0.828 | 0.75 | 0.86 |
| image_seule | 2.03 | 0.681 | 0.82 | 0.666 | 0.88 | 0.42 |
| meteo_seule | 2.51 | 0.715 | 0.82 | 0.795 | 0.31 | 1.00 |

- **Surveillance** (service `monitor`, Prometheus, Grafana), par période de 40 prédictions, alerte après 2 périodes de suite au-delà du seuil :
  MMD² des embeddings image > 0.086 ; luminosité hors [-0.126 ; 0.260] ; KS max météo > 0.501 ; PSI des probabilités > 1.13 ; images manquantes > 50% ; rappel glissant (3 périodes, labels différés) < 0.5.
  Seuils = quantile 99 % de la statistique sur des périodes tirées de la saison de validation : une saison normale déclenche donc ~1 % de fausses alertes par statistique.
- **Réentraînement** : alerte -> ajustement fin sur les nouvelles données (DVC) -> challenger comparé au champion sur la validation propre et dérivée -> promotion de l'alias seulement si les critères sont remplis ; l'ancienne version garde l'alias `precedent` (retour arrière en une commande).
- **Données personnelles** : journal minimisé (ni image, ni coordonnées, ni identifiant de parcelle), conservé 90 jours ; voir `docs/IA_RESPONSABLE.md`.

<div class="pagebreak"></div>

## Annexe B — Fiche de données (data card)


Version des données : celle de `dvc.lock` au tag `task4` (récupération : `dvc pull`, voir le README).
Rapport de statistiques généré automatiquement : `data/processed/reports/stats.md`.

### 1. Objet

Classification binaire du **stress hydrique** (0/1) de parcelles céréalières (Béja, Jendouba),
saisons novembre → mai, du 2019-11-01 au 2025-05-31. Un échantillon = un site à une date *t* :
un patch Sentinel-2 de 640 m × 640 m + la série météo / sol des 30 jours avant *t* + un label.

### 2. Sources et licences

| Source | Contenu utilisé | Accès | Licence / conditions |
|---|---|---|---|
| Sentinel-2 L2A (ESA Copernicus), COG d'Element84 Earth Search (STAC `sentinel-2-l2a`) | 10 bandes (10 et 20 m) + couche de classification SCL | public, sans compte | données Copernicus Sentinel libres et gratuites ; mention requise : « Contains modified Copernicus Sentinel data 2019-2025 » |
| NASA POWER (API journalière, communauté AG) | T2M, T2M_MAX, T2M_MIN, PRECTOTCORR, RH2M, ALLSKY_SFC_SW_DWN, WS2M, GWETTOP, GWETROOT | public, sans compte | données NASA libres ; remerciement au projet POWER du NASA Langley Research Center |
| ESA WorldCover 10 m 2021 (v200) | classe d'occupation du sol (40 = cropland) pour choisir les sites | public (S3), sans compte | CC BY 4.0 ; citer Zanaga et al., 2022 |

### 3. Volumes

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

### 4. Prétraitements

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

### 5. Biais et limites connus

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

### 6. Usage prévu

Recherche et enseignement (projet de Deep Learning, ING5 Data Science, Université SESAME). Non validé
pour une décision agronomique réelle.

### 7. Déploiement et surveillance (T6)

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
<div class="pagebreak"></div>

## Annexe C — Guide de reproduction

**Prérequis.** Python 3.9, Git, DVC ; Docker et Docker Compose pour le service. Toutes les commandes se lancent à la
racine du dépôt.

| Étape | Commande | Effet |
|---|---|---|
| 1. Code | `git clone https://github.com/medali-chihi/deep_learning.git && cd deep_learning && git checkout v1.0` | version exacte du rapport |
| 2. Environnement | `python -m venv venv`, puis `pip install -r requirements.txt -r requirements-dev.txt` et PyTorch CPU 2.8 | dépendances figées |
| 3. Données | `dvc pull` (stockage partagé), sinon `dvc repro validate_processed` (≈ 3 h depuis les sources publiques) | données identiques au commit |
| 4. Tests | `pytest -q` ; `ruff check .` | 75 tests |
| 5. T4 | `git checkout task4 && dvc pull && dvc repro evaluate` | 15 entraînements, `reports/results.md` ; au tag `v1.0`, ces étapes sont signalées modifiées car `src/train.py` a évolué en T5 |
| 6. T5 | `dvc repro t5_select` (≈ 2 h sur CPU) | optimisation, validation croisée, ablations, robustesse, XAI, modèle final |
| 7. T6 hors Docker | `dvc repro t6_retrain` | paquet ONNX, registre, test de charge, scénario de dérive, réentraînement |
| 8. Service | `docker compose up --build` | API :8000, interface :8501, MLflow :5000, Grafana :3000, Prometheus :9090 |
| 9. Dérive contre la pile | `python -m src.monitoring.scenario --url http://localhost:8000` | flux dérivé visible dans Grafana |
| 10. Promotion manuelle | `python -m src.serving.registry promote --version <n>` | l'API charge la version sans redémarrer |
| 11. Déploiement | `git tag v1.x && git push --tags`, puis sur la cible `sh deploy.sh` | images GHCR, release, relance de la pile |

**Expériences.** `mlflow ui --backend-store-uri sqlite:///mlflow.db` (expériences `projet7-stress-hydrique`,
`projet7-t5-*`, `projet7-t6-serving` ; registre `projet7-stress-hydrique`).

**Démonstration hors service.** `streamlit run app/demo.py` présente tout le projet en lecture seule des sorties du
pipeline.

## Annexe D — Références

1. Adebayo, J. et al. Sanity Checks for Saliency Maps. NeurIPS, 2018.
2. Akiba, T. et al. Optuna: A Next-generation Hyperparameter Optimization Framework. KDD, 2019.
3. Arevalo, J. et al. Gated Multimodal Units for Information Fusion. ICLR (workshop), 2017.
4. Baltrušaitis, T., Ahuja, C., Morency, L.-P. Multimodal Machine Learning: A Survey and Taxonomy. IEEE TPAMI, 2019.
5. Breck, E. et al. The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction. IEEE Big
   Data, 2017.
6. Dietterich, T. G. Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms.
   Neural Computation, 1998.
7. Drusch, M. et al. Sentinel-2: ESA's Optical High-Resolution Mission for GMES Operational Services. Remote Sensing
   of Environment, 2012.
8. Gao, B.-C. NDWI — A Normalized Difference Water Index for Remote Sensing of Vegetation Liquid Water from Space.
   Remote Sensing of Environment, 1996.
9. Gebru, T. et al. Datasheets for Datasets. Communications of the ACM, 2021.
10. Gretton, A. et al. A Kernel Two-Sample Test. Journal of Machine Learning Research, 2012.
11. Guo, C. et al. On Calibration of Modern Neural Networks. ICML, 2017.
12. Hessel, J., Lee, L. Does My Multimodal Model Learn Cross-modal Interactions? It's Harder to Tell than You Might
    Think! EMNLP, 2020.
13. Kamilaris, A., Prenafeta-Boldú, F. X. Deep Learning in Agriculture: A Survey. Computers and Electronics in
    Agriculture, 2018.
14. Kreuzberger, D., Kühl, N., Hirschl, S. Machine Learning Operations (MLOps): Overview, Definition, and
    Architecture. IEEE Access, 2023.
15. Mitchell, M. et al. Model Cards for Model Reporting. FAT*, 2019.
16. Nagrani, A. et al. Attention Bottlenecks for Multimodal Fusion. NeurIPS, 2021.
17. Neverova, N. et al. ModDrop: Adaptive Multi-modal Gesture Recognition. IEEE TPAMI, 2016.
18. Paleyes, A., Urma, R.-G., Lawrence, N. D. Challenges in Deploying Machine Learning: A Survey of Case Studies. ACM
    Computing Surveys, 2022.
19. Perez, E. et al. FiLM: Visual Reasoning with a General Conditioning Layer. AAAI, 2018.
20. Rabanser, S., Günnemann, S., Lipton, Z. Failing Loudly: An Empirical Study of Methods for Detecting Dataset
    Shift. NeurIPS, 2019.
21. Sculley, D. et al. Hidden Technical Debt in Machine Learning Systems. NeurIPS, 2015.
22. Selvaraju, R. R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV,
    2017.
23. Sundararajan, M., Taly, A., Yan, Q. Axiomatic Attribution for Deep Networks. ICML, 2017.
24. Wang, W., Tran, D., Feiszli, M. What Makes Training Multi-modal Classification Networks Hard? CVPR, 2020.
25. You, J. et al. Deep Gaussian Process for Crop Yield Prediction Based on Remote Sensing Data. AAAI, 2017.
26. Zadeh, A. et al. Tensor Fusion Network for Multimodal Sentiment Analysis. EMNLP, 2017.
27. Zanaga, D. et al. ESA WorldCover 10 m 2021 v200. Zenodo, 2022.
28. Loi organique n° 2004-63 du 27 juillet 2004 portant sur la protection des données à caractère personnel
    (Tunisie). Règlement (UE) 2016/679 (RGPD).
29. Documentation : FastAPI, Pydantic, ONNX Runtime, MLflow Model Registry, DVC, Docker et Docker Compose, GitHub
    Actions, Prometheus, Grafana ; données Copernicus Sentinel (2019-2025), NASA POWER (NASA Langley Research Center).
