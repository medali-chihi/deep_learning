"""Comment marche le modèle (tâches 3 et 4) : schéma, rôle de chaque bloc, les 5 variantes, l'entraînement."""
import pandas as pd
import streamlit as st
import yaml

from app.core import NAMES, TINT, flow, page_header, project, results

cfg, splits, _ = project()
res = results()
M, T = cfg["model"], cfg["train"]
W = cfg["alignment"]["window_days"]
n_bands = len(cfg["sentinel2"]["bands"]) - len(cfg["alignment"]["image_bands_exclude"])
extra = " + ".join(c.upper() for c in cfg["alignment"].get("image_extra_channels", []))
n_feat = len(cfg["meteo"]["parameters"])
px = cfg["sentinel2"]["patch_size_px"]

page_header("🧠 Comment marche le modèle",
            "Deux réseaux « spécialistes » résument chacun leur source, puis une fusion décide comment les combiner.")

# ---------------------------------------------------------------- schéma
dot = f"""
digraph G {{
  rankdir=LR; bgcolor="transparent"; nodesep=0.5; ranksep=0.7;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=16, color="#9a9a9a", fillcolor="#f4f4f4",
        margin="0.25,0.12"];
  edge [color="#8c8c8c", fontname="Helvetica", fontsize=13, fontcolor="#555"];
  img  [label="Image\\n{n_bands} bandes + {extra}\\n{px} × {px} pixels", fillcolor="#e3efff"];
  met  [label="Météo\\n{W} jours × {n_feat} mesures", fillcolor="#ffeee2"];
  cnn  [label="CNN\\nlit l'image"];
  gru  [label="GRU\\nlit la météo\\njour après jour"];
  gmu  [label="Fusion GMU\\nz = part de l'image\\n1 − z = part de la météo", fillcolor="#e8f8f2", penwidth=2.5];
  head [label="Tête de\\ndécision"];
  out  [label="P(stress)\\nentre 0 et 1", shape=ellipse, fillcolor="#fde8e8"];
  img -> cnn; met -> gru;
  cnn -> gmu [label=" résumé ({M['d']}) "];
  gru -> gmu [label=" résumé ({M['d']}) "];
  gmu -> head -> out;
}}"""
flow([
    ("Entrées", TINT["blue"], [("🛰️ Image", f"{n_bands} bandes + {extra}, {px} × {px} pixels"),
                            ("🌦️ Météo", f"{W} jours × {n_feat} mesures")]),
    ("Spécialistes", TINT["gray"], [("CNN", f"lit l'image → résumé de {M['d']} nombres"),
                                 ("GRU", f"lit la météo jour après jour → résumé de {M['d']} nombres")]),
    ("Fusion", TINT["green"], [("🔀 GMU", "porte z = part donnée à l'image, 1 − z = part donnée à la météo")]),
    ("Décision", TINT["gray"], [("🎯 Tête", "petit réseau qui transforme le mélange en probabilité")]),
    ("Sortie", TINT["pink"], [("P(stress)", "entre 0 et 1 ; au-dessus du seuil → « stress »")]),
])
with st.expander("Schéma au format Graphviz"):
    st.graphviz_chart(dot, use_container_width=True)
st.caption("Si une source manque (nuages, météo absente), son résumé est remplacé par un « jeton » appris : le "
           "modèle répond quand même.")

c = st.columns(4)
blocks = [
    ("👁️ CNN (image)", "Un réseau à convolutions qui repère des motifs dans l'image : zones vertes, sol nu, "
                       "textures. Il produit un résumé de l'image."),
    ("⏱️ GRU (météo)", f"Un réseau récurrent qui lit les {W} jours de météo dans l'ordre et retient ce qui compte "
                      "(ex. « pas de pluie depuis 3 semaines »)."),
    ("🔀 Fusion GMU", "Pour chaque exemple, elle calcule une porte z qui dit combien faire confiance à l'image "
                     "et à la météo, puis mélange les deux résumés."),
    ("🎯 Tête de décision", "Un petit réseau qui transforme le résumé combiné en probabilité de stress. Au-dessus "
                           "d'un seuil choisi sur la validation, la réponse est « stress »."),
]
for col, (title, txt) in zip(c, blocks):
    with col.container(border=True, height=190):
        st.markdown(f"**{title}**  \n{txt}")

# ---------------------------------------------------------------- variantes
st.subheader("Les 5 modèles comparés")
st.markdown("Pour savoir si la fusion apporte vraiment quelque chose, on la compare à des modèles plus simples. "
            f"Chacun est entraîné **{len(T['seeds'])} fois** (graines {', '.join(map(str, T['seeds']))}).")
how = {"none": "—", "late": "moyenne des deux avis", "concat": "résumés mis côte à côte", "gmu": "mélange pondéré "
       "par la porte z"}
rows = []
for v in T["variants"]:
    spec = M["variants"][v]
    r = next((res["runs"][(v, s)] for s in T["seeds"] if (v, s) in res["runs"]), {})
    rows.append({"Modèle": NAMES[v], "Utilise": " + ".join("🛰️ image" if m == "image" else "🌦️ météo"
                                                             for m in spec["modalities"]),
                 "Combinaison": how.get(spec["fusion"], spec["fusion"]),
                 "Paramètres appris": f"{r.get('n_parameters', 0):,}".replace(",", " "),
                 "Rôle": {"image_only": "référence : que vaut l'image seule ?",
                          "meteo_only": "référence : que vaut la météo seule ?",
                          "late": "fusion la plus simple", "concat": "fusion simple intermédiaire",
                          "gmu": "fusion retenue en T3"}.get(v, "")})
st.dataframe(pd.DataFrame(rows), hide_index=True)

# ---------------------------------------------------------------- entraînement
st.subheader("Comment il a été entraîné")
tricks = [
    ("🎲 Retirer une source au hasard (modality dropout)",
     f"Pendant l'entraînement, l'image est retirée dans {int(100 * M['modality_dropout']['image'])} % des cas et la "
     f"météo dans {int(100 * M['modality_dropout']['meteo'])} % : le modèle apprend à répondre même s'il manque "
     "une source (ex. ciel nuageux)."),
    ("⚖️ Donner plus de poids aux cas de stress",
     "Il y a environ 4 exemples sains pour 1 en stress : chaque erreur sur un cas de stress compte davantage dans "
     "la perte (BCE pondérée), sinon le modèle répondrait toujours « pas de stress »."),
    ("🔄 Varier les exemples (augmentations)",
     "Images retournées ou tournées, petit bruit sur la météo… mais **jamais sur la pluie**, car elle fait partie "
     "de la définition du stress."),
    ("🧩 Apprendre aussi chaque source séparément",
     f"Des petites têtes auxiliaires (poids {M['aux_loss_weight']}) obligent chaque réseau à être utile seul."),
    ("⏹️ S'arrêter au bon moment (early stopping)",
     f"Au plus {T['epochs']} époques ; arrêt si le score de validation ne progresse plus pendant "
     f"{T['early_stopping_patience']} époques ; on garde la meilleure version."),
    ("🎯 Seuil choisi sur la validation, test utilisé une seule fois",
     "Le seuil de décision maximise le F1 sur la validation. Le test n'est regardé qu'à la toute fin, comme un "
     "examen."),
    ("🔁 Résultats reproductibles",
     "Graines fixées et calculs déterministes : relancer donne exactement les mêmes poids (vérifié par un test)."),
]
cols = st.columns(2)
for i, (title, txt) in enumerate(tricks):
    with cols[i % 2].expander(title):
        st.markdown(txt)

with st.expander("⚙️ Réglages exacts (configs/params.yaml)"):
    st.code(yaml.safe_dump({"model": M, "train": T, "augment": cfg["augment"]}, allow_unicode=True,
                           sort_keys=False), language="yaml")
