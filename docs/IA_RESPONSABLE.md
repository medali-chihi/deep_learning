# IA responsable — analyse des risques et données personnelles (T6, partie E)

Système : classification du stress hydrique (0/1) de parcelles de blé du nord-ouest tunisien, à partir
d'un patch Sentinel-2 et de 30 jours de météo NASA POWER. Le modèle servi est le registre MLflow
`projet7-stress-hydrique`, alias `champion` (fiche : `reports/t6/package/MODEL_CARD.md`).

## 1. Usage prévu et usages abusifs

**Usage prévu.** Signaler un **risque** de stress hydrique à un agronome ou un conseiller agricole, pour
qu'il priorise ses visites de terrain. Outil d'aide à la décision et d'enseignement. **Non validé pour une
décision agronomique réelle.**

| Usage abusif ou hors domaine | Pourquoi c'est un problème | Garde-fou |
|---|---|---|
| Décider seul d'irriguer ou de ne pas irriguer | le label est une règle (NDMI + pluie), pas une mesure de terrain | l'API rend une probabilité, un mode et des avertissements ; la fiche modèle impose un humain dans la boucle |
| Contrôler ou sanctionner un agriculteur (subvention, assurance, quota d'eau) | erreurs fréquentes sur une saison (16 cas de stress au test) ; aucune garantie au niveau d'une parcelle | usage exclu par la fiche modèle ; pas d'identifiant de parcelle ou d'exploitant dans l'API |
| Autres régions, cultures, saisons (été), capteurs | hors distribution : 12 sites, Béja/Jendouba, novembre → mai, Sentinel-2 L2A | dérive surveillée (MMD², KS, PSI) ; bornes physiques des entrées (erreur 422) |
| Interpréter l'explication comme une cause | Shapley et occlusion décrivent le modèle, pas l'agronomie | rappel dans l'interface et dans `/explain` |

## 2. Biais connus

- **Label construit.** La pluie entre dans le label, ce qui avantage la modalité météo. Le modèle apprend
  donc la règle, pas le stress physiologique réel.
- **Jours clairs seulement.** 31 % des images ont été rejetées pour nuages à la collecte, et les jours
  nuageux sont souvent humides. En production, une image nuageuse fait passer en mode `meteo_seule`,
  moins précis (rappel test 0,31).
- **Région.** Au test, AUC-PR de 0,14 à Béja (4 cas de stress) et de 1,00 à Jendouba (12 cas) pour la
  graine déployée. Les effectifs sont trop faibles pour conclure, mais l'écart doit être suivi.
- **Météo grossière.** Maille NASA POWER d'environ 50 km : environ 4 séries distinctes pour 12 sites. Deux
  parcelles voisines reçoivent la même météo.
- **Saisons.** Le taux de stress varie de 12 % à 40 % selon la saison. Les seuils sont fixés sur une seule
  saison de validation.

## 3. Conséquences des erreurs

| Erreur | Conséquence pour l'utilisateur | Choix fait |
|---|---|---|
| **Faux négatif** (stress manqué) | irrigation ou visite trop tardive, perte de rendement | coût jugé le plus élevé : seuil choisi pour un rappel ≥ 0,8 sur la validation (le seuil de T5, à 0,954, donnait un rappel nul au test) |
| **Faux positif** (fausse alerte) | visite ou irrigation inutile, perte de confiance dans l'outil | précision mesurée au test (0,86 en mode `fusion`) ; suivie en production avec les labels différés (`/feedback`) |
| **Mode dégradé** silencieux | l'utilisateur croit à une prédiction image + météo | la réponse donne `mode`, `modalities_used`, `missing_modalities` et un avertissement chiffré |
| **Dérive** non vue | dégradation progressive (nouveau capteur, nouvelle saison) | alertes par modalité, performance glissante, boucle challenger / champion, retour arrière par l'alias `precedent` |

## 4. Limites

720 échantillons et 16 cas de stress au test : les intervalles de confiance sont larges (AUC-PR test
0,79 ± 0,06 sur 5 graines). La calibration n'est vérifiée que sur une saison. Le scénario de dérive est
**simulé** (assombrissement progressif des images), ses labels aussi. Les seuils d'alerte n'ont donc pas été
validés sur une vraie dérive. Pas d'évaluation par des agronomes.

## 5. Données personnelles

### 5.1 Ce que le système traite

| Donnée | Personnelle ? | Traitement |
|---|---|---|
| Images Sentinel-2 (10 m) | non en soi : une parcelle n'est pas une personne | — |
| Coordonnées ou identifiant d'une parcelle | **oui, indirectement** : reliées au cadastre ou à un registre agricole, elles identifient l'exploitant | jamais envoyées à l'API (le patch d'exemple est sans coordonnées) ; jamais journalisées |
| Météo NASA POWER | non | — |
| Adresse IP du client | **oui** | journal d'accès d'uvicorn désactivé (`--no-access-log`) ; pas d'IP dans les métriques |
| Prédiction + label de retour | indirectement, si on peut les relier à une parcelle | identifiant de requête aléatoire (UUID) sans lien avec la parcelle |

### 5.2 Mesures

- **Minimisation.** Le journal (`logs/serving/predictions.jsonl`) contient seulement : horodatage,
  identifiant aléatoire, période, version du modèle, mode, modalités manquantes, probabilité, prédiction,
  latence, fraction nuageuse, moyennes des canaux et de la météo, embedding image (64 nombres). Il ne
  contient ni l'image brute, ni des coordonnées, ni l'identifiant d'une parcelle, ni l'IP. Le test
  `test_feedback_metrics_and_minimised_log` vérifie la liste fermée des clés.
- **Conservation limitée.** 90 jours (`t6.api.retention_days`), purge au démarrage et chaque jour.
- **Finalité.** Le journal ne sert qu'à la surveillance de la dérive et de la performance.
- **Sécurité.** Conteneurs non root ; seul le port de l'API est utile à l'extérieur. Les ports MLflow,
  Prometheus et Grafana restent sur le réseau local. Grafana est en lecture anonyme : il faut un mot de passe
  administrateur avant toute exposition.

### 5.3 Cadre légal

| | Tunisie : loi organique n° 2004-63 du 27 juillet 2004 | Union européenne : RGPD (règlement 2016/679) |
|---|---|---|
| Autorité | INPDP (Instance nationale de protection des données personnelles) | autorité nationale (CNIL en France, etc.) |
| Formalités | **déclaration préalable** à l'INPDP pour tout traitement (autorisation pour certains cas : données sensibles, transfert à l'étranger) | pas de déclaration ; principe de responsabilité (registre des traitements, AIPD si risque élevé) |
| Principes | finalité déterminée, données adéquates et non excessives, exactitude, durée limitée | licéité, limitation des finalités, minimisation, exactitude, limitation de la conservation, sécurité |
| Droits | accès, rectification, opposition | accès, rectification, effacement, limitation, portabilité, opposition, pas de décision entièrement automatisée (art. 22) |
| Transfert hors du pays | autorisation de l'INPDP | pays adéquat ou garanties appropriées |

**Pour ce projet.** Le service ne reçoit aucune donnée nominative. Le risque vient de la
**ré-identification** d'une parcelle et de son exploitant par les coordonnées. On ne les collecte donc pas.
En déploiement réel :

1. déclarer le traitement à l'INPDP si l'outil reçoit des identifiants de parcelle ou d'exploitant ;
2. héberger en Tunisie, ou obtenir l'autorisation de transfert : les images GHCR ne contiennent pas de
   données, seul le code est publié ;
3. garder un humain dans la décision, comme l'exige l'article 22 du RGPD pour un partenaire européen ;
4. informer les exploitants concernés de la finalité, de la durée de conservation et de leurs droits.

### 5.4 Licences des données

« Contains modified Copernicus Sentinel data 2019-2025 » ; NASA POWER, avec remerciement au NASA Langley
Research Center ; ESA WorldCover 2021 sous CC BY 4.0 (Zanaga et al., 2022).
