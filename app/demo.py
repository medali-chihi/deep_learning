"""Interface du projet 7 (Streamlit) : présentation guidée de tout le travail (données, modèle, essais,
résultats, suivi MLflow, pipeline DVC et reproductibilité).

Lecture seule des sorties du pipeline. Lancer depuis la racine du projet :
    streamlit run app/demo.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                                   # les chemins de params.yaml sont relatifs à la racine
sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Stress hydrique du blé", page_icon="🌾", layout="wide")

from app.core import git_info

nav = st.navigation({
    "Présentation": [st.Page("views/accueil.py", title="Accueil", icon="🏠", default=True),
                     st.Page("views/lexique.py", title="Lexique des termes", icon="📖")],
    "1 · Les données (T2)": [st.Page("views/donnees.py", title="Données collectées", icon="🛰️")],
    "2 · Le modèle (T3 · T4)": [st.Page("views/architecture.py", title="Comment ça marche", icon="🧠"),
                                st.Page("views/explorateur.py", title="Essayer le modèle", icon="🔬")],
    "3 · Les résultats (T4)": [st.Page("views/resultats.py", title="Résultats", icon="🏁"),
                               st.Page("views/experiences.py", title="Expériences MLflow", icon="🧪")],
    "4 · Évaluation approfondie (T5)": [st.Page("views/t5.py", title="Optimisation, robustesse, XAI", icon="🔬")],
    "5 · Qualité (DataOps)": [st.Page("views/pipeline.py", title="Reproductibilité", icon="⚙️")],
}, expanded=True)

with st.sidebar:
    g = git_info()
    st.caption(f"Projet 7 · Deep Learning · ING5 Data Science · Université SESAME  \n"
               f"Version du code : `{g['commit'] or '?'}`")

nav.run()
