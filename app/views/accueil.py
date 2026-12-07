"""Accueil : le projet raconté en quatre étapes, en langage simple."""
import streamlit as st

from app.core import NAMES, fr, project, results

cfg, splits, sites = project()
res = results()
metrics = res["metrics"] or {}
V = metrics.get("variants", {})

st.title("🌾 Repérer le manque d'eau du blé depuis l'espace")
st.markdown(
    f"<p style='font-size:1.15rem;opacity:.85'>Une parcelle de blé manque-t-elle d'eau ? Ce projet répond à cette "
    f"question pour <b>{len(sites)} parcelles</b> du nord-ouest tunisien (Béja et Jendouba), saison après saison, "
    f"en combinant des <b>images satellite</b> et la <b>météo</b>.</p>", unsafe_allow_html=True)

# ---------------------------------------------------------------- la question en une image
st.subheader("La question posée au modèle")
a, arrow1, b, arrow2, c = st.columns([3, 0.6, 3, 0.6, 3], vertical_alignment="center")
with a.container(border=True, height=200):
    st.markdown("### 🛰️ Une image satellite")
    st.markdown("Sentinel-2, un carré de **640 m × 640 m** autour de la parcelle, à une date donnée.")
with b.container(border=True, height=200):
    st.markdown(f"### 🌦️ La météo des {cfg['alignment']['window_days']} jours avant")
    st.markdown("Pluie, température, humidité du sol… (NASA POWER), **jusqu'à la veille** de l'image.")
with c.container(border=True, height=200):
    st.markdown("### 🧠 Le modèle répond")
    st.markdown("**Stress hydrique : oui ou non ?** avec une probabilité.")
arrow1.markdown("<div style='font-size:2.2rem;text-align:center'>＋</div>", unsafe_allow_html=True)
arrow2.markdown("<div style='font-size:2.2rem;text-align:center'>➜</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- chiffres clés
st.subheader("En chiffres")
k = st.columns(5)
k[0].metric("Parcelles suivies", len(sites), help="6 à Béja, 6 à Jendouba")
k[1].metric("Exemples (image + météo)", len(splits), help="Sur 5 saisons, de novembre 2019 à mai 2025")
k[2].metric("Exemples en stress", f"{fr(100 * splits['label'].mean(), 1)} %")
k[3].metric("Modèles entraînés", len(res["runs"]), help="5 types de modèles × 3 répétitions")
if V:
    best = max(V, key=lambda v: V[v]["test_auprc"]["mean"])
    k[4].metric("Meilleur score sur le test", fr(V[best]["test_auprc"]["mean"]), help=f"{NAMES[best]}, AUC-PR")

# ---------------------------------------------------------------- les étapes
st.subheader("Le projet en 4 étapes")
steps = [
    ("1", "🛰️ Collecter les données", "Tâche 2",
     ["Choix de 12 parcelles cultivées (carte ESA WorldCover)",
      "Téléchargement automatique des images et de la météo",
      "Images trop nuageuses écartées, contrôles qualité"],
     [("views/donnees.py", "Voir les données")]),
    ("2", "🧠 Concevoir le modèle", "Tâche 3",
     ["Un réseau pour l'image, un pour la météo",
      "Une « fusion » qui combine les deux (GMU)",
      "Pipeline automatique (DVC) et tests à chaque modification"],
     [("views/architecture.py", "Le modèle expliqué"), ("views/pipeline.py", "Le pipeline")]),
    ("3", "🏁 Entraîner et comparer", "Tâche 4",
     ["5 modèles : image seule, météo seule, 3 fusions",
      "Chacun entraîné 3 fois pour vérifier la stabilité",
      "Tout est enregistré dans MLflow"],
     [("views/resultats.py", "Voir les résultats"), ("views/experiences.py", "Expériences MLflow")]),
    ("4", "🔬 Essayer", "Démo",
     ["Choisir un exemple réel", "Voir l'image, la météo et la réponse des modèles",
      "Retirer l'image ou la météo pour voir l'effet"],
     [("views/explorateur.py", "Essayer le modèle")]),
]
cols = st.columns(4)
for col, (num, title, task, bullets, links) in zip(cols, steps):
    with col.container(border=True, height=400):
        st.caption(f"Étape {num} · {task}")
        st.markdown(f"#### {title}")
        st.markdown("\n".join(f"- {b}" for b in bullets))
        for page, label in links:
            st.page_link(page, label=label, icon="👉")

# ---------------------------------------------------------------- message principal
st.subheader("Ce qu'il faut retenir")
if V:
    val = {v: res_v["val_auprc"]["mean"] for v, res_v in V.items() if "val_auprc" in res_v}
    fus = [val[v] for v in V if len(cfg["model"]["variants"][v]["modalities"]) > 1]
    best_test = max(V, key=lambda v: V[v]["test_auprc"]["mean"])
    n_pos = int(splits.loc[splits.split == "test", "label"].sum())
    st.info(
        f"**Sur la validation (saison 2023-24)**, les modèles qui combinent image et météo sont nettement meilleurs "
        f"(score {fr(min(fus))} à {fr(max(fus))}, contre {fr(val['image_only'])} et {fr(val['meteo_only'])} "
        "pour une seule source).  \n"
        f"**Sur le test (saison 2024-25, jamais vue)**, c'est **{NAMES[best_test].lower()}** qui obtient le meilleur "
        f"score ({fr(V[best_test]['test_auprc']['mean'])}, contre {fr(V['gmu']['test_auprc']['mean'])} pour la GMU)."
        "  \nCe résultat « négatif » est expliqué dans la page **Résultats** : une seule saison de test, très "
        f"différente, avec seulement {n_pos} cas de stress, et la pluie qui fait partie de la définition du stress.",
        icon="💡")
st.caption("Nouveau sur le sujet ? Commencez par le **Lexique**, puis **Essayer le modèle** avec un exemple guidé.")
