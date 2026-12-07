"""Pipeline et reproductibilité : graphe DVC, rôle des étapes, Git/GitHub/CI, garanties, tests, commandes."""
import re

import pandas as pd
import streamlit as st

from app.core import ROOT, TINT, dvc_graph, flow, git_info, how_to_read, page_header, project

cfg, _, _ = project()
G = dvc_graph()
git = git_info()

page_header("⚙️ Pipeline et reproductibilité",
            "Tout le projet se reconstruit avec <b>une seule commande</b> (<code>dvc repro</code>), et chaque "
            "résultat peut être relié à la version exacte du code et des données.")

# ---------------------------------------------------------------- graphe
PHASES = {
    "1. Collecte": ["sites", "ingest_meteo", "ingest_sentinel2"],
    "2. Contrôle": ["validate_raw", "validate_processed"],
    "3. Préparation": ["preprocess_meteo", "preprocess_sentinel2", "build_samples", "split", "report"],
    "4. Modélisation": ["train", "evaluate"],
}
FILL = {"1. Collecte": "#e3efff", "2. Contrôle": "#e8f8f2", "3. Préparation": "#fff4dc", "4. Modélisation": "#fde8ee"}
DESC = {
    "sites": "choisit les 12 parcelles cultivées (WorldCover)",
    "ingest_meteo": "télécharge la météo NASA POWER",
    "ingest_sentinel2": "télécharge les images Sentinel-2",
    "validate_raw": "contrôle les données brutes (arrêt si problème)",
    "preprocess_meteo": "nettoie la météo",
    "preprocess_sentinel2": "calcule réflectances, NDVI, NDMI, masque de nuages",
    "build_samples": "associe image + 30 jours de météo + label",
    "split": "sépare entraînement / validation / test par saison",
    "validate_processed": "vérifie la cohérence et l'absence de fuite",
    "report": "écrit le rapport de statistiques",
    "train": "entraîne les modèles (5 variantes × 3 graines)",
    "evaluate": "évalue chaque modèle une fois sur le test",
}
phase_of = {s: p for p, ss in PHASES.items() for s in ss}

def reduce(edges):
    """Réduction transitive : retire a → c quand un autre chemin a → … → c existe (graphe plus lisible)."""
    succ = {}
    for a, b in edges:
        succ.setdefault(a, set()).add(b)

    def reach(a, target, skip):
        stack, seen = [x for x in succ.get(a, ()) if (a, x) != skip], set()
        while stack:
            x = stack.pop()
            if x == target:
                return True
            if x not in seen:
                seen.add(x)
                stack += list(succ.get(x, ()))
        return False
    return [(a, b) for a, b in edges if not reach(a, b, (a, b))]


lines = ['digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.45;',
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="#9a9a9a", '
         'margin="0.18,0.08"];', 'edge [color="#8c8c8c", arrowsize=0.8];']
for phase, names in PHASES.items():
    for n in names:
        if n in G["stages"]:
            k = G["stages"][n]["n"]
            label = n + (f"\\n× {k} runs" if k > 1 else "")
            lines.append(f'"{n}" [label="{label}", fillcolor="{FILL[phase]}"];')
lines += [f'"{a}" -> "{b}";' for a, b in reduce(G["edges"])]
lines.append("}")
st.subheader("Le pipeline en un coup d'œil")
STEPS = [("1 · Collecte", ["sites", "ingest_meteo", "ingest_sentinel2"]),
         ("2 · Contrôle", ["validate_raw"]),
         ("3 · Préparation", ["preprocess_meteo", "preprocess_sentinel2", "build_samples", "split"]),
         ("4 · Contrôle et rapport", ["validate_processed", "report"]),
         ("5 · Modélisation", ["train", "evaluate"])]
COLOR = {"1": TINT["blue"], "2": TINT["green"], "3": TINT["yellow"], "4": TINT["green"], "5": TINT["pink"]}


def label(n):
    k = G["stages"][n]["n"]
    return f"{n}{f' (× {k})' if k > 1 else ''}"


flow([(t, COLOR[t[0]], [(label(n), DESC.get(n, "")) for n in names if n in G["stages"]]) for t, names in STEPS])
how_to_read("de gauche à droite, chaque boîte est une étape du pipeline (un script Python). Chaque étape utilise les "
            "sorties des étapes précédentes. Quand on modifie un fichier ou un réglage, `dvc repro` ne relance que "
            "les étapes concernées ; si une étape de contrôle échoue, tout s'arrête.")
with st.expander("🕸️ Graphe exact des dépendances (calculé à partir de dvc.yaml)"):
    st.graphviz_chart("\n".join(lines), use_container_width=True)
with st.expander("📋 Ce que fait chaque étape"):
    st.dataframe(pd.DataFrame([{"Phase": phase_of.get(n, ""), "Étape": n, "Rôle": DESC.get(n, ""),
                                "Sorties": ", ".join(s["outs"])} for n, s in G["stages"].items()]),
                 hide_index=True)

# ---------------------------------------------------------------- garanties
st.subheader("Les garanties de reproductibilité")
tests = {p.name: len(re.findall(r"^def test_", p.read_text(encoding="utf-8"), re.M))
         for p in sorted((ROOT / "tests").glob("test_*.py"))}
lock_out = sum(len(v.get("outs", [])) for v in G["lock"].values())
items = [
    ("🎲 Même hasard à chaque fois", f"Graine fixée ({cfg['seed']}), une graine par parcelle pour le choix des "
                                    "images, calculs PyTorch déterministes. Vérifié : relancer donne exactement les "
                                    "mêmes poids."),
    ("📦 Versions figées", "Toutes les bibliothèques ont une version exacte dans `requirements.txt` (Python 3.9)."),
    ("🗂️ Données versionnées", f"`dvc.lock` garde l'empreinte (md5) de {lock_out} sorties ; `dvc pull` récupère "
                              "exactement les mêmes fichiers depuis le stockage OneDrive. Les données ne sont jamais "
                              "dans Git."),
    ("⚙️ Un seul fichier de réglages", "Aucun chemin ni seuil écrit dans le code : tout est dans "
                                      "`configs/params.yaml`."),
    ("🧪 Tests automatiques", f"{sum(tests.values())} fonctions de test "
                             f"({', '.join(f'{k} : {v}' for k, v in tests.items())}) "
                             ": dimensions, modalité manquante, sur-apprentissage d'un lot, reproductibilité, "
                             "qualité des données."),
    ("🤖 Vérification à chaque envoi (CI)", "GitHub Actions installe le projet, vérifie le style (ruff), lance les "
                                           "tests et tout le pipeline sur un petit échantillon, entraînement compris."),
]
cols = st.columns(3)
for i, (t, txt) in enumerate(items):
    with cols[i % 3].container(border=True, height=170):
        st.markdown(f"**{t}**  \n{txt}")

# ---------------------------------------------------------------- git
st.subheader("Le code sur GitHub")
c1, c2 = st.columns([1, 1.6])
with c1.container(border=True):
    if git["url"]:
        st.markdown(f"[{git['url'].split('github.com/')[-1]}]({git['url']})  \n"
                    f"![CI]({git['url']}/actions/workflows/ci.yml/badge.svg)")
    st.markdown(f"- Branche : `{git['branch']}` · version actuelle : `{git['commit']}`"
                f"{' (modifications locales non enregistrées)' if git['dirty'] else ''}\n"
                + "\n".join(f"- Tag **{t}** → `{c}` ({'tâche 3' if t == 'task3' else 'tâche 4' if t == 'task4' else t})"
                            for t, c in git["tags"].items()))
    st.caption("Un tag marque la version exacte rendue pour une tâche.")
with c2:
    st.markdown("**Derniers enregistrements (commits)**")
    st.dataframe(git["log"].rename(columns={"commit": "Commit", "date": "Date", "message": "Message"}),
                 hide_index=True, height=260)

# ---------------------------------------------------------------- commandes
st.subheader("Tout reproduire chez soi")
st.code(f"""git clone {git['url'] or '<dépôt>'}.git
pip install -r requirements.txt            # bibliothèques aux versions exactes
dvc pull                                   # données et modèles (dossier OneDrive partagé)
dvc repro                                  # reconstruit ce qui manque, sinon « up to date »
pytest -q                                  # tests automatiques
streamlit run app/demo.py                  # cette interface""", language="bash")
