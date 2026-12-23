<div class="cover">

# Tâche 5 — Évaluation approfondie, optimisation et explicabilité

**Projet 7 : détection du stress hydrique du blé par fusion Sentinel-2 + météo (Béja, Jendouba)**

Module Deep Learning — ING5 Data Science — Université SESAME — A.U. 2026-2027

Binôme : Mohamed Ali Chihi et Rami Boukchim

Dépôt : `github.com/medali-chihi/deep_learning`, branche `tache5`, tag `task5`

</div>

<div class="pagebreak"></div>

## 1. Contexte et protocole

**Rappel du problème.** Un échantillon associe un patch Sentinel-2 de 64 × 64 pixels (8 bandes + NDVI) et la série
météo / humidité du sol des 30 jours qui précèdent l'image (NASA POWER, 9 variables). Le label vaut 1 (stress)
si le NDMI du patch est sous le 40ᵉ percentile du mois **et** si la pluie sur 30 jours est inférieure à 50 mm.
Il y a 720 échantillons sur 12 parcelles et 6 saisons : 475 pour l'entraînement (2019-2023), 111 pour la
validation (2023-24) et 134 pour le test (2024-25, dont **16 cas de stress**, soit une AUC-PR de 0,119 pour un
tirage au hasard).

**Point de départ (T4).** En T4, la GMU dominait sur la validation mais la météo seule gagnait sur le test
(0,736 contre 0,663). La T5 devait dire si ce « résultat négatif » était réel ou un effet d'une seule saison
de test, et le faire avec un protocole plus rigoureux.

**Règle suivie dans toute la T5.** Tous les choix sont faits sur les **données de développement** : les
hyperparamètres, le nombre d'époques, le seuil de décision, la température de calibration et le modèle final.
Le **test 2024-25 n'est lu que pour rapporter les résultats**. Tout est reproductible par `dvc repro` (54 étapes
`t5_*`, paramètres dans `configs/params.yaml > t5`) et tracé dans MLflow (expériences `projet7-t5-*`).

| Élément du protocole | Choix |
|---|---|
| Variabilité | 5 graines (42 à 46) par configuration + **validation croisée groupée par saison** (5 saisons de développement, une saison retenue à la fois, 3 graines, soit 15 scores par modèle) |
| Pas de fuite dans les plis | les fusions qui réutilisent des encodeurs pré-entraînés reprennent les modèles unimodaux entraînés **dans le même pli** ; nombre d'époques fixe = médiane des meilleures époques des runs finaux |
| Incertitude | moyenne ± écart-type sur les graines ; **IC à 95 % par bootstrap stratifié** (2 000 rééchantillonnages du test, nombre de stress conservé) |
| Tests | bootstrap apparié sur la différence d'AUC-PR ; **McNemar exact** sur les prédictions appariées (par graine et pour l'ensemble des graines) ; **Wilcoxon** sur les scores appariés (15 paires pli × graine, et 5 graines au test) |
| Métriques | AUC-PR (principale), ROC-AUC, F1, rappel et précision par classe, matrices de confusion, **ECE** et diagramme de fiabilité, avant et après mise à l'échelle de température ajustée sur la validation |

## 2. Partie B — Optimisation des hyperparamètres

**Outil et stratégie.** Nous utilisons Optuna avec l'échantillonneur bayésien TPE (graine 42) et l'élagage par
la médiane (après 8 époques et 5 essais de démarrage). L'objectif est l'AUC-PR de validation au meilleur point
de contrôle (40 époques au plus, arrêt anticipé après 8 époques sans progrès). La recherche est lancée par une
étape DVC (`t5_hpo_*`, script `src/t5/optimize.py`). Chaque variante a un run MLflow parent, et chaque essai y
est un run imbriqué.

**Budget fixe et équité.** Le budget de **30 essais par variante** a été déclaré dans `params.yaml` avant la
recherche. Il est **identique pour les 5 variantes**, les baselines unimodales et les fusions simples comprises.
Toutes les variantes ont ensuite été ré-entraînées avec leur meilleure configuration sur 5 graines.

**Espace de recherche et justification.**

| Hyperparamètre | Domaine | Variantes | Justification |
|---|---|---|---|
| lr fusion + tête / lr encodeurs | 1e-4 – 1e-2 / 1e-4 – 3e-3 (log) | toutes | des encodeurs pré-entraînés demandent souvent un taux plus bas que les couches neuves |
| taille de batch | 16, 32, 64 | toutes | 475 exemples : 8 à 30 pas par époque |
| weight decay | 1e-5 – 1e-2 (log) | toutes | petit jeu de données, donc risque de sur-apprentissage |
| dropout / largeur de la tête | 0 – 0,5 / 16, 32, 64 | toutes | régularisation de la tête |
| dimension commune d_h | 32, 64, 128 | concat, GMU | capacité de la représentation fusionnée |
| modality dropout image / météo | 0 – 0,5 chacun | concat, GMU | robustesse à une modalité absente (images nuageuses) |
| poids des pertes auxiliaires | 0 – 1 | concat, GMU | force chaque encodeur à apprendre seul |
| initialisation des encodeurs, puis dégel | de zéro / pré-entraînés, puis figés 0, 5, 10 ou toujours | fusions | stratégie de dégel |
| profondeur (concat) / type de porte (GMU) | 1 ou 2 couches / porte vectorielle ou scalaire | propre à la fusion | hyperparamètres du module de fusion |

Les encodeurs sont fixes (CNN de largeur 32, GRU de 64 unités, d = 64) : c'est ce qui permet de réutiliser les
encodeurs unimodaux entraînés dans les fusions.

| Variante | Essais terminés / élagués | Durée | Meilleure AUC-PR validation (1 graine) | AUC-PR validation, 5 graines | Hyperparamètres les plus influents (fANOVA) |
|---|---|---|---|---|---|
| Image seule | 29 / 1 | 12 min | 0,814 | 0,752 ± 0,050 | weight decay (0,37), lr (0,21) |
| Météo seule | 20 / 10 | 4 min | 0,817 | 0,802 ± 0,013 | weight decay (0,48), lr encodeur (0,47) |
| Fusion tardive | 29 / 1 | 12 min | 0,899 | 0,859 ± 0,033 | weight decay (0,79) |
| Concaténation | 26 / 4 | 14 min | 0,906 | 0,891 ± 0,011 | weight decay (0,34), modality dropout image (0,24) |
| GMU | 23 / 7 | 16 min | 0,898 | 0,880 ± 0,019 | **modality dropout image (0,29)**, lr (0,27), poids auxiliaire (0,25) |

Configuration retenue pour la GMU : encodeurs **pré-entraînés et affinés dès le début** (lr encodeurs 1,9e-3,
lr fusion 8,2e-4), batch de 16, d_h = 64, **porte scalaire**, modality dropout de 0,42 pour l'image et de 0,05
pour la météo, poids auxiliaire de 0,26, dropout de la tête de 0,31. Les trois fusions choisissent toutes des
encodeurs **pré-entraînés**.

![](hpo/gmu_history.png)
<p class="caption">Figure 1 — Historique de l'étude Optuna de la GMU (points : essais terminés, croix : élagués, rouge : meilleur jusqu'ici).</p>

![](hpo/gmu_slices.png)
<p class="caption">Figure 2 — Sensibilité de la GMU à ses deux hyperparamètres les plus influents (essais Optuna).</p>

**Analyse.** (1) La régularisation (weight decay, modality dropout) est le facteur dominant partout, ce qui est
attendu avec 475 exemples. (2) L'écart entre le meilleur essai (1 graine) et la moyenne sur 5 graines
(−0,02 à −0,06) mesure **l'optimisme de la sélection sur une seule validation** : c'est pourquoi les comparaisons
qui suivent reposent sur les 5 graines et sur la validation croisée. (3) Le pré-entraînement des encodeurs est
choisi par les trois fusions : avec si peu de données, apprendre les encodeurs et la fusion en même temps est
plus difficile que de partir d'encodeurs déjà spécialisés.

## 3. Partie A — Résultats et tests statistiques

| Modèle | AUC-PR test | IC 95 % | ROC-AUC | Rappel / précision stress | ECE brute → température | AUC-PR validation croisée |
|---|---|---|---|---|---|---|
| Image seule | 0,523 ± 0,068 | [0,371 ; 0,749] | 0,891 | 0,60 / 0,51 | 0,194 → 0,196 | 0,499 ± 0,192 |
| Météo seule | 0,548 ± 0,204 | [0,404 ; 0,709] | 0,841 | 0,16 / 0,74 | 0,180 → 0,151 | 0,563 ± 0,186 |
| Fusion tardive | **0,796 ± 0,101** | [0,635 ; 0,931] | 0,914 | 0,23 / 0,37 | 0,217 → 0,168 | 0,744 ± 0,104 |
| Concaténation | 0,789 ± 0,056 | [0,636 ; 0,919] | **0,922** | 0,33 / 0,53 | **0,060** → 0,088 | **0,781 ± 0,085** |
| GMU | 0,742 ± 0,058 | [0,577 ; 0,885] | 0,904 | 0,28 / 0,71 | 0,079 → 0,095 | 0,767 ± 0,114 |

![](eval/cv_by_season.png)
<p class="caption">Figure 3 — Validation croisée par saison : AUC-PR sur la saison retenue (moyenne ± écart-type sur 3 graines ; trait noir : hasard).</p>

**Tests : GMU contre le meilleur unimodal (météo seule, choisi sur la validation croisée) et contre la meilleure fusion simple (concaténation).**

| GMU comparée à | Δ AUC-PR test [IC 95 %] | McNemar (ensemble) | Wilcoxon, validation croisée (15 paires) |
|---|---|---|---|
| Météo seule | **+0,194 [+0,105 ; +0,286]**, p bootstrap < 0,001 | b = c = 0, p = 1 | **Δ médian +0,139, p < 0,001** |
| Image seule | +0,219 [+0,001 ; +0,382], p = 0,049 | 10 / 7, p = 0,63 | **Δ médian +0,261, p < 0,001** |
| Concaténation | −0,047 [−0,108 ; +0,026], p = 0,23 | 0 / 4, p = 0,13 | Δ médian +0,001, p = 0,93 |
| Fusion tardive | −0,054 [−0,119 ; +0,023], p = 0,18 | 0 / 2, p = 0,50 | Δ médian 0,000, p = 0,52 |

**Conclusions.**

1. **Le résultat négatif de T4 ne tient pas.** Sur les 5 saisons de la validation croisée, toutes les fusions
   dépassent nettement les modèles unimodaux, avec un écart significatif (Wilcoxon, p < 0,001). Sur le test, la
   GMU dépasse la météo seule de +0,19 d'AUC-PR, avec un IC qui exclut 0. En T4, la météo seule avait gagné
   grâce à une saison de test favorable. Une fois optimisée sur la validation, elle perd au test (0,548 ± 0,204)
   et elle est très variable d'une saison à l'autre (0,36 à 0,80).
2. **Les trois fusions sont statistiquement équivalentes** (tous les p > 0,1). La GMU n'apporte pas de gain de
   performance mesurable par rapport à une fusion simple.
3. **McNemar est peu informatif ici.** Le seuil de décision choisi sur la validation (prévalence 25 %) est trop
   strict pour le test (prévalence 12 %). Les fusions prédisent presque toutes les observations « non-stress »,
   donc elles diffèrent rarement entre elles. Les mesures sans seuil (AUC-PR, ROC-AUC) sont élevées, mais le
   rappel au seuil reste bas (0,23 à 0,33). **Le seuil est le maillon faible** à traiter en T6 (recalibrage sur
   des données récentes).
4. **Calibration.** La concaténation et la GMU sont bien calibrées (ECE de 0,06 à 0,08). La mise à l'échelle
   de température, ajustée sur la validation, améliore les modèles mal calibrés (météo, fusion tardive) mais pas
   les modèles déjà calibrés : le décalage entre saisons limite ce qu'on peut corriger sur une seule saison.

![](eval/roc_pr.png)
<p class="caption">Figure 4 — Courbes ROC et précision-rappel sur le test (probabilité moyenne des 5 graines).</p>

![](eval/reliability.png)
<p class="caption">Figure 5 — Diagrammes de fiabilité (test) avant (rouge) et après (bleu) mise à l'échelle de température.</p>

**Analyse d'erreurs (GMU, ensemble des 5 graines, test).** Toutes les erreurs sont des **faux négatifs**
(14 stress manqués sur 16, aucune fausse alerte), à cause du seuil élevé (0,895). Elles se concentrent dans
trois situations :

- **en début de saison** : taux d'erreur de 39 % en novembre et de 25 % en décembre, contre moins de 6 % ensuite ;
  les 16 stress du test tombent presque tous en novembre-décembre ;
- **près de la frontière du label** : taux d'erreur de 19 % contre 5 % ailleurs ; tous les stress manqués ont une
  pluie sur 30 jours entre 32 et 49 mm, juste sous le seuil de 50 mm ;
- **quand image et météo se contredisent** : taux d'erreur de 41 % quand l'image seule et la météo seule ne donnent
  pas la même réponse, contre 6 % sinon. Dans ces cas, l'image seule voyait souvent juste (probabilités de 0,7 à
  0,9) alors que la GMU donnait peu de poids à l'image (porte d'environ 0,26).

Les nuages (patchs à moins de 90 % clairs) n'expliquent pas les erreurs (11 % contre 10 %). Plusieurs erreurs
concernent le même jour sur plusieurs sites (par exemple le 2024-11-03 et le 2024-11-08 à Jendouba) : ces sites
partagent la même série météo (maille NASA POWER d'environ 50 km), donc une seule météo trompeuse produit
plusieurs erreurs à la fois.

## 4. Partie C — Études d'ablation

Chaque ligne change **un seul composant** de la GMU optimisée. Les autres hyperparamètres sont gardés, et chaque
configuration est entraînée sur 5 graines.

| Configuration | AUC-PR validation | AUC-PR test | Écart au modèle complet (test) |
|---|---|---|---|
| **Modèle complet** (GMU, encodeurs pré-entraînés affinés) | 0,880 ± 0,019 | 0,742 ± 0,058 | — |
| Sans image (météo seule) | 0,769 ± 0,048 | 0,649 ± 0,072 | −0,093 |
| Sans météo (image seule) | 0,734 ± 0,030 | 0,454 ± 0,068 | **−0,288** |
| GMU → concaténation | 0,888 ± 0,006 | 0,738 ± 0,099 | −0,004 |
| GMU → fusion tardive | 0,848 ± 0,020 | 0,822 ± 0,041 | +0,080 |
| Sans modality dropout | 0,884 ± 0,006 | 0,775 ± 0,043 | +0,033 |
| Sans pertes auxiliaires | 0,879 ± 0,013 | 0,734 ± 0,084 | −0,008 |
| Encodeurs entraînés de zéro | 0,896 ± 0,005 | 0,628 ± 0,113 | **−0,114** |
| **Encodeurs pré-entraînés et figés** | 0,874 ± 0,015 | **0,851 ± 0,026** | **+0,109** |
| Porte scalaire → porte vectorielle | 0,880 ± 0,012 | 0,795 ± 0,061 | +0,053 |
| Sans augmentation de données | 0,879 ± 0,012 | 0,768 ± 0,086 | +0,026 |

**Discussion.**

- **Les deux modalités sont indispensables.** Retirer la météo coûte −0,29 et retirer l'image −0,09 au test,
  avec des baisses de la même ampleur sur la validation.
- **Le pré-entraînement des encodeurs est le composant le plus utile.** Entraîner les encodeurs de zéro donne la
  meilleure validation (0,896) mais le pire test (0,628 ± 0,113) : c'est du sur-apprentissage de la saison de
  validation. **Figer** les encodeurs pré-entraînés donne le meilleur test (0,851) et la plus faible variance,
  avec seulement 9 636 paramètres entraînés au lieu de 131 940.
- **Composants supprimables sans perte significative :** les pertes auxiliaires, la porte (concaténation
  équivalente), le modality dropout et l'augmentation. Leurs écarts sont dans l'écart-type entre graines.
- **Mise en garde.** Les variantes qui gagnent au test (encodeurs figés, fusion tardive) ne gagnent pas sur la
  validation. Les choisir sur la base du test serait une fuite. Elles indiquent une direction pour T6 (moins de
  paramètres libres et plus de pré-entraînement), mais ne changent pas la sélection faite en partie F.

## 5. Partie D — Robustesse

Les 25 modèles finaux (5 variantes × 5 graines) sont soumis à des perturbations de **test** d'intensité
croissante (`src/t5/robustness.py`), avec 5 tirages aléatoires par niveau.

![](robustness/robustness_0.png)
<p class="caption">Figure 6 — Modalité absente à l'inférence (0, 25, 50, 100 % des échantillons) : AUC-PR au test, moyenne ± écart-type sur 5 graines.</p>

**Modalité manquante.** C'est le cas réaliste du projet : 31 % des images sont perdues à cause des nuages,
alors que la météo est toujours disponible.

| Image absente | 0 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|
| Fusion tardive | 0,796 | 0,516 | 0,389 | 0,319 |
| Concaténation | 0,789 | 0,649 | 0,533 | 0,252 |
| **GMU** | 0,742 | 0,604 | 0,536 | **0,469** |
| Météo seule (référence) | 0,548 | 0,548 | 0,548 | 0,548 |

La **GMU** se dégrade le plus doucement : sans aucune image, elle garde 0,469, contre 0,252 pour la
concaténation. C'est l'effet de son fort modality dropout sur l'image (0,42) et de la porte. Mais aucune fusion
ne remplace un vrai modèle météo quand l'image manque partout. **Recommandation pour T6** : quand l'image est
absente, il vaut mieux basculer vers le modèle météo seul. Sans météo, les fusions tombent au niveau de l'image
seule (environ 0,5).

![](robustness/robustness_1.png)
<p class="caption">Figure 7 — Corruptions de l'image : bruit gaussien, flou, occlusion de type nuage (pixels masqués).</p>

![](robustness/robustness_2.png)
<p class="caption">Figure 8 — Corruptions de la météo : bruit gaussien, valeurs aberrantes (±5 écarts-types), derniers jours manquants.</p>

**Corruptions.**

- **Météo.** Toutes les fusions se dégradent de façon monotone avec le bruit et les valeurs aberrantes
  (concaténation : de 0,789 à 0,577 avec un bruit de 2 écarts-types, et à 0,501 avec 30 % de valeurs
  aberrantes), tout en restant au-dessus de la météo seule. La GMU est la plus sensible aux valeurs aberrantes
  (0,419). Il faudra donc filtrer les valeurs aberrantes à l'entrée de l'API (T6).
- **Image.** Le flou dégrade peu (de 0,789 à 0,748 pour la concaténation). Le bruit et l'occlusion produisent un
  effet **non monotone**, voire une hausse de l'AUC-PR (la GMU passe de 0,742 à 0,805 avec 50 % d'occlusion).
  Avec 16 stress au test, ces écarts restent proches de la variabilité entre graines. Ils indiquent surtout que
  la composante image est mal ajustée à la saison 2024-25, ce que confirme la galerie (partie E).

**Incohérence entre modalités.** On associe à chaque image la météo d'un autre échantillon du test. Quand les
deux labels diffèrent, les fusions suivent le label de la météo dans 46 à 48 % des cas et celui de l'image dans
52 à 54 % des cas : elles combinent les deux sans en privilégier une. **Aucune fusion ne détecte l'incohérence** :
l'entropie des prédictions et la porte de la GMU (0,445 → 0,459) ne changent pas. C'est un point à surveiller
en production (contrôle de cohérence date / site en amont).

![](robustness/mismatch.png)
<p class="caption">Figure 8 bis — Image et météo de deux échantillons différents : quelle modalité le modèle suit-il ?</p>

**Décalage de distribution.**

- **Temporel** (validation croisée, figure 3) : le classement des modèles dépend de la saison retenue. Par
  exemple, la GMU obtient 0,815 en 2019-20 mais 0,615 en 2021-22, une saison très peu stressée (11,7 %). Les
  fusions restent au-dessus des unimodaux dans les 5 saisons.
- **Géographique** (entraînement sur une région, test sur l'autre, 3 graines) : les AUC-PR sont dominées par la
  prévalence (5,7 % de stress à Béja contre 18,8 % à Jendouba), donc nous comparons les ROC-AUC. Un modèle GMU
  entraîné à Béja transfère bien vers Jendouba (ROC-AUC 0,75 → 0,98), mais un modèle entraîné à Jendouba
  transfère mal vers Béja (0,82 → 0,62). Le test de Béja ne contient que 4 stress, donc ces résultats sont
  indicatifs.


## 6. Partie E — Explicabilité

### E.1 Contribution des modalités

Avec deux modalités, la valeur de Shapley se calcule **exactement** à partir des 4 combinaisons « présente /
absente ». Une modalité absente est remplacée par le jeton appris, comme lors d'une inférence sans image. Le
calcul se fait sur le logit de stress, pour les 134 exemples du test et les 5 graines.

| Fusion | \|φ image\| | \|φ météo\| | \|interaction\| | Part de la météo | Part de la météo sur les erreurs |
|---|---|---|---|---|---|
| Fusion tardive | 1,15 | 1,75 | 2,16 | 60 % | 59 % |
| Concaténation | 2,59 | 4,51 | 0,71 | 63 % | 54 % |
| GMU | 1,60 | 2,48 | 1,75 | 61 % | **69 %** |

![](xai/shapley.png)
<p class="caption">Figure 9 — Valeurs de Shapley moyennes (en valeur absolue) par classe, pour les trois fusions.</p>

La météo porte environ 60 % de la contribution dans les trois fusions, ce qui est cohérent avec un label qui
contient la pluie. L'image reste une source majeure (environ 40 %). Sur les erreurs, la GMU s'appuie davantage
sur la météo (69 %), ce qui rejoint l'analyse d'erreurs : elle n'a pas suivi l'image quand celle-ci avait raison.

**Interactions : projection EMAP (Hessel et Lee, 2020).** La projection EMAP remplace le modèle par la meilleure
somme « fonction de l'image + fonction de la météo ».

| Fusion | AUC-PR du modèle | AUC-PR de la projection EMAP | Part de variance additive (R²) |
|---|---|---|---|
| Fusion tardive | 0,796 ± 0,101 | 0,821 ± 0,072 | 0,96 |
| Concaténation | 0,789 ± 0,056 | 0,746 ± 0,129 | 0,98 |
| **GMU** | 0,742 ± 0,058 | **0,553 ± 0,211** | **0,65** |

La fusion tardive et la concaténation se comportent comme une **somme de contributions indépendantes**. La GMU
est la seule à exploiter de **vraies interactions** entre modalités : sa projection additive perd 0,19 d'AUC-PR,
et 35 % de la variance de ses logits n'est pas additive. C'est l'effet attendu de la porte (la météo module le
poids de l'image), mais **ces interactions n'améliorent pas la performance** (partie A).

### E.2 Explications à l'intérieur de chaque modalité (GMU, graine 42)

- **Image : Integrated Gradients, Grad-CAM, occlusion, permutation.** Les bandes les plus utilisées sont
  **swir22** (|IG| de 0,61 ; une permutation fait chuter l'AUC-PR de 0,46), le red-edge (rededge3, rededge1) et
  le proche infrarouge. Ce sont les bandes sensibles à l'eau et à la vigueur de la végétation. Comme nir08 et
  swir16, qui définissent le NDMI, ont été retirées de l'entrée (anti-fuite), le modèle s'appuie sur swir22, la
  seule bande SWIR restante.
- **Météo : IG sur la carte jours × variables, occlusion de fenêtres de 5 jours, permutation.** Les variables
  dominantes sont la **pluie** (PRECTOTCORR : |IG| de 2,28 ; −0,46 d'AUC-PR en permutation), puis **l'humidité
  du sol de surface** (GWETTOP : −0,37), l'humidité de l'air et la température minimale.

![](xai/importance.png)
<p class="caption">Figure 10 — Importance moyenne (|IG|) par canal image, par variable météo et par jour de la fenêtre.</p>

![](xai/gallery.png)
<p class="caption">Figure 11 — Galerie (test) : vrais positifs, vrais négatifs et faux négatifs. De gauche à droite : image RGB, NDVI, IG image (rouge : vers le stress), Grad-CAM, IG météo (jours × variables, avec la pluie journalière en noir) ; titre : label, probabilité, porte et valeurs de Shapley.</p>

**Lecture de la galerie.**

- **Vrais positifs** (Jendouba, 2024-12-03 ; pluie de 31 mm, NDMI de −0,17 sous le seuil de −0,10) : les deux
  modalités poussent vers le stress (φ image de +1,8, φ météo de +1,3) et la porte donne 57 % à l'image.
- **Vrais négatifs** (pluie de 160 mm) : la météo suffit (φ météo de −3,8 à −5,2) et la porte ferme presque
  l'image (3 à 5 %).
- **Faux négatif typique** (beja_01, 2024-12-13) : l'image pousse vers le stress (φ +0,84) mais la météo, avec
  48 mm de pluie (à 2 mm du seuil), domine (φ −5,96). La porte ne laisse que 5 % à l'image, et le modèle manque
  un stress juste à la frontière de la règle.

### E.3 Évaluation des explications

| Méthode | Suppression (aire, plus bas = plus fidèle) | Insertion (aire, plus haut = plus fidèle) |
|---|---|---|
| Image — IG | **0,859** | **0,908** |
| Image — Grad-CAM | 0,864 | 0,852 |
| Image — occlusion 8 × 8 | 0,888 | 0,853 |
| Image — ordre aléatoire | 0,887 | 0,887 |
| Météo — IG | **0,831** | **0,934** |
| Météo — occlusion 5 jours | 0,884 | 0,895 |
| Météo — ordre aléatoire | 0,914 | 0,906 |

**Fidélité.** Les attributions IG sont plus fidèles que le hasard dans les deux modalités et pour les deux
courbes. Pour la météo, supprimer d'abord les cases jugées importantes fait chuter la confiance bien plus vite
qu'un ordre aléatoire (0,83 contre 0,91). Grad-CAM n'est meilleur que le hasard qu'en suppression, et
l'occlusion par carrés n'est pas plus fidèle que le hasard. Le modèle semble lire des propriétés globales du
patch (moyennes de bandes) plutôt que des zones localisées.

**Cohérence (randomisation en cascade des poids, Adebayo et al. 2018).**

| Couches randomisées (du haut vers le bas, cumulées) | IG image | Grad-CAM | IG météo |
|---|---|---|---|
| tête | 0,64 | 0,39 | 0,79 |
| + fusion | 0,68 | 0,17 | 0,81 |
| + encodeur météo | 0,76 | 0,36 | **0,22** |
| + tout l'encodeur image | 0,52 | **−0,05** | 0,24 |

Les valeurs sont des corrélations de Spearman avec les cartes du modèle entraîné. **Grad-CAM et IG météo
réussissent le test** : leurs cartes perdent toute ressemblance une fois les poids détruits (corrélations de
−0,05 et 0,24). **IG image le réussit seulement en partie** : la corrélation reste de 0,52 même avec un modèle
détruit, car « gradient × entrée » hérite de la structure de l'image d'entrée. Les cartes IG image doivent donc
être lues avec prudence. Les importances par bande et les permutations, qui ne dépendent pas de cet effet, sont
plus fiables.

![](xai/fidelity.png)
<p class="caption">Figure 12 — Courbes de suppression (traits pleins) et d'insertion (pointillés), image et météo.</p>

<div class="pagebreak"></div>

## 7. Partie F — Sélection du modèle final

**Critères, déclarés avant les résultats** (`params.yaml > t5.selection`). Le test n'entre pas dans la règle.

1. **Éligibilité pour le déploiement en T6 sur CPU** : latence p95 ≤ 50 ms pour un échantillon et taille ≤ 5 Mo.
2. **Performance** : AUC-PR de la validation croisée par saison.
3. **Égalité** (écart ≤ 0,02) : départage par le score de robustesse sur la **validation** (50 % de modalité
   absente et corruptions d'intensité moyenne), puis par le nombre de paramètres.

| Modèle | AUC-PR validation croisée | Robustesse (validation) | Latence p50 / p95 (1 thread) | Taille | Paramètres | AUC-PR test (information) |
|---|---|---|---|---|---|---|
| Image seule | 0,499 | 0,728 | 3,1 / 3,5 ms | 0,42 Mo | 108 033 | 0,523 |
| Météo seule | 0,563 | 0,745 | 0,9 / 1,1 ms | 0,08 Mo | 19 681 | 0,548 |
| Fusion tardive | 0,744 | 0,810 | 4,2 / 7,9 ms | 0,50 Mo | 126 658 | 0,796 |
| **Concaténation** | **0,781** | **0,837** | 4,3 / 5,1 ms | 0,53 Mo | 136 035 | 0,789 |
| GMU | 0,767 | 0,825 | 4,0 / 4,9 ms | 0,52 Mo | 131 940 | 0,742 |

**Décision.** Tous les modèles sont éligibles (moins de 8 ms et moins de 1 Mo). La concaténation et la GMU sont
à égalité sur la validation croisée (0,781 contre 0,767). La concaténation est plus robuste sur la validation
(0,837 contre 0,825), donc le **modèle final est la fusion par concaténation** (encodeurs pré-entraînés, figés
10 époques puis affinés, 2 couches de fusion). La GMU, retenue en T3 pour son interprétabilité, reste comme modèle d'analyse. Les tests de la
partie A montrent qu'elle n'est pas meilleure, et elle est moins robuste aux valeurs aberrantes de la météo ;
en revanche elle se comporte mieux quand l'image manque complètement.

**Graine déployée** : 42 (meilleure AUC-PR de validation, 0,906 ; test 0,829). Seuil de décision : 0,954 (F1
maximal sur la validation). Température de calibration : 2,11.

**Compression (bonus).** Nous avons testé la quantification dynamique int8 des couches linéaires et du GRU.

| Version | Taille | Latence p50 / p95 | AUC-PR validation | AUC-PR test |
|---|---|---|---|---|
| float32 | 0,53 Mo | 4,0 / 4,9 ms | 0,906 | 0,829 |
| int8 dynamique | 0,43 Mo (−20 %) | 4,7 / 6,8 ms | 0,897 | 0,824 |

La perte de performance est négligeable, mais le gain est faible : le modèle est déjà petit et les convolutions,
qui dominent le calcul, ne sont pas quantifiées par cette méthode. Nous gardons donc la version float32.

**Registre MLflow.** Le modèle est enregistré sous `projet7-stress-hydrique`, version 1, alias `champion`, avec
la configuration, le point de contrôle, les statistiques de normalisation, le seuil, la température, le commit
Git et l'empreinte `dvc.lock`.

**Point d'attention pour T6.** Au seuil choisi sur la validation (0,954), la graine déployée **ne signale aucun
stress au test** (rappel de 0), alors que son classement est bon (AUC-PR de 0,83 ; 1,00 à Jendouba). La
prévalence passe de 25 % (validation) à 12 % (test), et les probabilités se décalent d'une saison à l'autre. Nous
n'avons **pas** corrigé ce seuil avec le test, ce qui serait une fuite. Pour la T6, nous proposons : (a) de
choisir le seuil sur la validation avec un objectif de rappel, par exemple ≥ 0,8, déclaré à l'avance ; (b) de
le recalibrer en début de saison sur les premières observations ; (c) de surveiller la distribution des
probabilités (dérive).


## 8. Conclusion

- **Protocole.** Avec 5 graines, une validation croisée par saison, des IC bootstrap et des tests appariés, les
  résultats sont plus fiables que ceux de T4 et en corrigent la conclusion. La fusion image + météo est
  **significativement meilleure** que chaque modalité seule (Wilcoxon p < 0,001 ; +0,19 d'AUC-PR au test).
- **Optimisation équitable.** Les 5 variantes ont reçu le même budget Optuna. La régularisation et le
  pré-entraînement des encodeurs sont les leviers principaux.
- **Ablations.** Les deux modalités et le pré-entraînement sont indispensables. Porte, pertes auxiliaires,
  modality dropout et augmentation n'apportent pas de gain significatif.
- **Explicabilité.** La météo porte environ 60 % de la décision (pluie, humidité du sol) et l'image environ 40 %
  (swir22, red-edge). Seule la GMU exploite des interactions, sans gain de performance.
- **Robustesse.** Les fusions résistent mieux que les unimodaux aux corruptions. La GMU est la plus robuste à
  l'absence totale d'image (0,469 contre 0,252 pour la concaténation), mais aucune fusion ne détecte une
  incohérence entre l'image et la météo.
- **Modèle final.** La **concaténation** (validation croisée 0,781, la meilleure ; robustesse sur la validation
  0,837 ; 4 ms ; 0,5 Mo) est enregistrée dans MLflow (`projet7-stress-hydrique` v1, alias `champion`). Sur le
  test, elle obtient 0,789 [0,636 ; 0,919].
- **Limites.** Il n'y a que 16 stress au test, le label est construit (sans vérité terrain) et la pluie fait
  partie du label. La météo est grossière (environ 4 séries distinctes pour 12 sites). Le seuil de décision se
  transpose mal d'une saison à l'autre.
- **Pour T6.** Il faudra servir le modèle par une API avec le seuil et la température enregistrés dans le
  registre MLflow, surveiller la dérive des saisons (prévalence, distribution des probabilités) et recalibrer le
  seuil en début de saison.

<div class="pagebreak"></div>

## Annexe A — Fiche modèle (model card)

### Fiche modèle — Concaténation (projet 7, stress hydrique du blé)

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

## Annexe B — Reproductibilité

| Commande | Effet |
|---|---|
| `dvc repro t5_select` | rejoue toute la T5 (HPO, entraînements, plis, ablations, robustesse, XAI, sélection) |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | expériences `projet7-t5-hpo` (études Optuna), `-final`, `-cv`, `-ablation`, `-shift` ; registre `projet7-stress-hydrique` |
| `streamlit run app/demo.py` | démonstration (page « Évaluation approfondie (T5) », test de robustesse en direct) |
| `pytest -q` | 58 tests, dont 10 propres à la T5 (gel des encodeurs, Shapley exact, EMAP, McNemar, ECE, perturbations) |

Références : Dietterich (1998) ; Akiba et al. (2019, Optuna) ; Guo et al. (2017, calibration) ; Hendrycks et
Dietterich (2019, corruptions) ; Hessel et Lee (2020, EMAP) ; Selvaraju et al. (2017, Grad-CAM) ; Sundararajan
et al. (2017, Integrated Gradients) ; Adebayo et al. (2018, sanity checks) ; Mitchell et al. (2019, model cards) ;
Arevalo et al. (2017, GMU).
