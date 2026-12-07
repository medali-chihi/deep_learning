"""Lexique : les mots techniques du projet expliqués simplement."""
import streamlit as st

from app.core import page_header

page_header("📖 Lexique", "Les mots techniques du projet, expliqués simplement. Tapez un mot pour filtrer.")

TERMS = {
    "🛰️ Les données": [
        ("Sentinel-2", "Satellites européens (programme Copernicus) qui photographient la Terre tous les ~5 jours, "
                       "avec 13 « couleurs » (bandes), dont certaines invisibles à l'œil (infrarouge)."),
        ("Patch", "Le petit carré d'image découpé autour d'une parcelle : 64 × 64 pixels de 10 m, soit 640 m de côté."),
        ("Bande spectrale", "Une « couleur » mesurée par le satellite : bleu, vert, rouge, proche infrarouge (nir), "
                            "infrarouge court (swir)…"),
        ("Réflectance", "La part de lumière renvoyée par le sol ou la plante, entre 0 et 1, pour chaque bande."),
        ("NDVI", "Indice de vigueur de la végétation, calculé avec le rouge et le proche infrarouge. "
                 "Plus il est élevé, plus la plante est verte et dense."),
        ("NDMI", "Indice d'humidité des feuilles, calculé avec le proche infrarouge (nir08) et l'infrarouge court "
                 "(swir16). Plus il est bas, plus les feuilles sont sèches. Sert à définir le label."),
        ("SCL / masque de nuages", "Couche fournie avec l'image qui dit, pour chaque pixel, s'il s'agit de nuage, "
                                   "d'ombre, d'eau, de sol… Les images à plus de 30 % de nuages sont écartées."),
        ("NASA POWER", "Service gratuit de la NASA qui donne la météo journalière (pluie, température, "
                       "rayonnement, humidité du sol) pour n'importe quel point du globe."),
        ("ESA WorldCover", "Carte mondiale de l'occupation du sol (cultures, forêt, ville…) à 10 m, utilisée pour "
                           "vérifier que les parcelles sont bien cultivées."),
    ],
    "🏷️ Le label et le découpage": [
        ("Stress hydrique", "La plante manque d'eau. Ici : NDMI sous la normale du mois ET moins de 50 mm de pluie "
                            "sur 30 jours. C'est une règle construite, pas une mesure de terrain."),
        ("Label", "La « bonne réponse » associée à chaque exemple (1 = stress, 0 = pas de stress)."),
        ("Percentile", "Le 40e percentile du NDMI d'un mois = la valeur sous laquelle se trouvent les 40 % les plus "
                       "secs de ce mois (calculée sur les saisons d'entraînement uniquement)."),
        ("Entraînement / validation / test", "Trois groupes d'exemples séparés par saison : le modèle apprend sur "
                                             "l'entraînement, on règle les choix sur la validation, et le test sert "
                                             "une seule fois à la fin, comme un examen."),
        ("Fuite de données", "Quand le modèle a accès, sans le vouloir, à la réponse (ou à des informations du "
                             "futur). Exemple évité : on retire de l'image les bandes qui servent à calculer le NDMI."),
    ],
    "🧠 Le modèle": [
        ("Modalité", "Une source d'information : ici l'image et la météo."),
        ("CNN", "Réseau de neurones spécialisé pour les images : il repère des motifs (textures, zones vertes ou "
                "sèches)."),
        ("GRU", "Réseau de neurones pour les séries dans le temps : il lit la météo jour après jour."),
        ("Fusion", "La façon de combiner l'image et la météo. Tardive = moyenne des deux avis ; concaténation = "
                   "on met les deux résumés côte à côte ; GMU = mélange pondéré appris."),
        ("GMU et porte z", "Gated Multimodal Unit : pour chaque exemple, le modèle calcule une porte z entre 0 et 1 "
                           "qui dit quelle part il accorde à l'image (z) et à la météo (1 − z)."),
        ("Modalité manquante", "Quand l'image (nuages) ou la météo n'est pas disponible. Le modèle la remplace par "
                               "un « jeton » appris et continue à répondre."),
        ("Modality dropout", "Pendant l'entraînement, on retire parfois une modalité au hasard pour que le modèle "
                             "apprenne à se débrouiller sans."),
        ("Graine (seed)", "Le nombre qui fixe le hasard (initialisation, mélange). Même graine = même résultat. "
                          "Chaque modèle est entraîné avec 3 graines pour vérifier la stabilité."),
        ("Époque", "Un passage complet sur les exemples d'entraînement."),
        ("Early stopping", "On arrête l'entraînement quand le score de validation ne progresse plus (10 époques), "
                           "et on garde la meilleure version."),
    ],
    "🏁 Les scores": [
        ("Probabilité", "Le modèle donne un nombre entre 0 et 1 : sa confiance qu'il y a du stress."),
        ("Seuil de décision", "Au-dessus du seuil, on dit « stress ». Il est choisi sur la validation (meilleur F1), "
                              "jamais sur le test."),
        ("AUC-PR", "Score principal, entre 0 et 1 : mesure si le modèle classe bien les cas de stress avant les "
                   "autres, sans dépendre du seuil. Un tirage au hasard obtient la proportion de stress (~0,12 au "
                   "test). Adapté quand les cas positifs sont rares."),
        ("ROC-AUC", "Autre score de classement entre 0,5 (hasard) et 1 (parfait), moins sévère quand les cas de "
                    "stress sont rares."),
        ("Rappel", "Parmi les vrais cas de stress, la part que le modèle a trouvés."),
        ("F1", "Compromis entre le rappel et la précision (part de vraies alertes parmi les alertes)."),
        ("Matrice de confusion", "Tableau des bonnes et mauvaises réponses : stress trouvés, stress manqués, "
                                 "fausses alertes, cas sains bien reconnus."),
    ],
    "⚙️ L'outillage": [
        ("Pipeline", "La chaîne d'étapes automatiques : télécharger → contrôler → préparer → étiqueter → découper "
                     "→ entraîner → évaluer."),
        ("DVC", "Outil qui relance le pipeline (dvc repro) et garde la trace de la version exacte des données "
                "(dvc.lock), stockées sur OneDrive."),
        ("MLflow", "Le « cahier de laboratoire » : chaque entraînement y est enregistré avec ses réglages, ses "
                   "courbes, ses scores et la version du code."),
        ("Git / GitHub", "Historique du code. Les tags task3 et task4 marquent les versions rendues."),
        ("CI (intégration continue)", "À chaque envoi sur GitHub, une machine vérifie automatiquement le code "
                                      "(style, tests, pipeline sur un petit échantillon)."),
        ("Reproductibilité", "Relancer donne exactement le même résultat : graines fixées, versions figées, données "
                             "versionnées."),
    ],
}

q = st.text_input("Rechercher un mot", placeholder="ex. NDMI, AUC-PR, GMU…").strip().lower()
for section, items in TERMS.items():
    shown = [(t, d) for t, d in items if not q or q in t.lower() or q in d.lower()]
    if not shown:
        continue
    st.subheader(section)
    cols = st.columns(2)
    for i, (term, desc) in enumerate(shown):
        with cols[i % 2].container(border=True):
            st.markdown(f"**{term}**  \n{desc}")
