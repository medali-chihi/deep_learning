"""Expériences MLflow : tous les entraînements, comparaison de courbes, détail d'un run, traçabilité."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from app.core import (
    SHORT,
    fr,
    how_to_read,
    metric_history,
    mlflow_artifact_file,
    mlflow_artifacts,
    mlflow_runs,
    page_header,
    port_open,
    project,
    start_mlflow_ui,
    variant_scale,
)

cfg, _, _ = project()
runs = mlflow_runs()
port = cfg["mlflow"].get("ui_port", 5000)

page_header("🧪 Expériences MLflow",
            "MLflow est le <b>cahier de laboratoire</b> du projet : chaque entraînement y est enregistré "
            "automatiquement avec ses réglages, ses courbes, ses scores et la version exacte du code et des données.")

c1, c2 = st.columns([3, 1.2], vertical_alignment="center")
c1.markdown(f"Cette page lit directement la base MLflow (`{cfg['mlflow']['tracking_uri']}`, expérience "
            f"`{cfg['mlflow']['experiment']}`). Pour l'interface MLflow complète :")
with c2:
    if port_open(port):
        st.link_button("🚀 Ouvrir l'interface MLflow", f"http://127.0.0.1:{port}", use_container_width=True)
    elif st.button("▶️ Démarrer l'interface MLflow", use_container_width=True):
        start_mlflow_ui()
        st.success(f"Démarrage… ouvrez http://127.0.0.1:{port} dans quelques secondes.")

if runs.empty:
    st.warning("Aucun run trouvé : la base `mlflow.db` est absente (elle n'est pas dans Git). Lancer `dvc repro` "
               "pour la recréer.")
    st.stop()

R = pd.DataFrame({
    "run_id": runs["run_id"], "Run": runs["tags.mlflow.runName"],
    "variant": runs.get("tags.variant", runs["params.variant"]),
    "Graine": runs["params.seed"].astype(int), "Type": runs.get("tags.model_type"),
    "AUC-PR validation": runs.get("metrics.best_val_auprc"), "AUC-PR test": runs.get("metrics.test_auprc"),
    "Seuil": runs.get("metrics.threshold"), "Paramètres": runs["params.n_parameters"].astype(int),
    "Commit": runs["tags.git_commit"].str[:7],
    "Code modifié ?": runs["tags.git_dirty"].map({"False": "non", "True": "oui"}),
    "Données (splits)": runs["tags.data_splits_md5"].str[:8],
    "Date": pd.to_datetime(runs["start_time"]).dt.strftime("%d/%m/%Y %H:%M")})
R["Modèle"] = R["variant"].map(SHORT)
main = R[R["AUC-PR test"].notna()]
extra = R[R["AUC-PR test"].isna()]

# ---------------------------------------------------------------- chiffres et traçabilité
k = st.columns(4)
k[0].metric("Entraînements enregistrés", len(R))
k[1].metric("Évalués sur le test", len(main), help="5 modèles × 3 graines")
same_code = main["Commit"].nunique() == 1 and (main["Code modifié ?"] == "non").all()
same_data = main["Données (splits)"].nunique() == 1
k[2].metric("Même version du code", "✅ oui" if same_code else "❌ non",
            help=f"commit {main['Commit'].iloc[0]}, sans modification locale" if same_code else None)
k[3].metric("Même version des données", "✅ oui" if same_data else "❌ non",
            help="empreinte (md5) des fichiers train / validation / test identique pour tous les runs")

# ---------------------------------------------------------------- tableau
st.subheader("Tous les entraînements")
st.dataframe(pd.concat([main, extra])[["Run", "Modèle", "Graine", "AUC-PR validation", "AUC-PR test", "Seuil",
                                       "Paramètres", "Commit", "Code modifié ?", "Données (splits)", "Date"]],
             hide_index=True, column_config={
                 "AUC-PR validation": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                 "AUC-PR test": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                 "Seuil": st.column_config.NumberColumn(format="%.3f")})
how_to_read("une ligne par entraînement. « Commit » et « Données » prouvent que tous les résultats viennent "
            "exactement du même code et des mêmes données.")

# ---------------------------------------------------------------- reproductibilité
dup = R[R.duplicated("Run", keep=False)]
for name, grp in dup.groupby("Run"):
    a, b = grp.iloc[0], grp.iloc[-1]
    ha, hb = metric_history(a.run_id, "val_auprc"), metric_history(b.run_id, "val_auprc")
    same = len(ha) == len(hb) and (ha["valeur"].round(10) == hb["valeur"].round(10)).all()
    (st.success if same else st.warning)(
        f"**Test de reproductibilité : {name} a été relancé** ({b['Date']}, commit {b['Commit']}). Les "
        f"{len(ha)} valeurs du score de validation, époque par époque, sont "
        f"{'**identiques** au run d’origine' if same else 'différentes du run d’origine'}.",
        icon="🔁" if same else "⚠️")

# ---------------------------------------------------------------- courbes
st.subheader("Comparer des courbes d'entraînement")
names = main["Run"].tolist()
c1, c2 = st.columns([2.2, 1])
default = [n for n in names if n.endswith(f"_s{cfg['train']['seeds'][0]}") and
           n.split("_s")[0] in ("gmu", "meteo_only", "image_only")]
chosen = c1.multiselect("Entraînements", names, default=default, max_selections=6)
METRICS = {"val_auprc": "Score de validation (AUC-PR)", "train_loss": "Perte d'entraînement",
           "val_loss": "Perte de validation", "lr": "Taux d'apprentissage", "epoch_time_s": "Temps par époque (s)",
           "memory_mb": "Mémoire (Mo)"}
metric = c2.selectbox("Mesure", list(METRICS), format_func=METRICS.get)
if chosen:
    parts = []
    for n in chosen:
        r = main[main.Run == n].iloc[0]
        parts.append(metric_history(r.run_id, metric).assign(Run=n, Modèle=r["Modèle"], Graine=str(r["Graine"])))
    h = pd.concat(parts)
    ch = alt.Chart(h).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=36)).encode(
        x=alt.X("époque:Q", title="Époque"), y=alt.Y("valeur:Q", title=METRICS[metric]),
        color=alt.Color("Modèle:N", scale=variant_scale(cfg), legend=alt.Legend(orient="top")),
        strokeDash=alt.StrokeDash("Graine:N", legend=alt.Legend(orient="top")),
        tooltip=["Run:N", alt.Tooltip("époque:Q", title="Époque"), alt.Tooltip("valeur:Q", format=".4f")])
    st.altair_chart(ch.properties(height=320), use_container_width=True)
    how_to_read("la couleur indique le modèle, le type de trait la graine. Pour le score de validation, plus c'est "
                "haut mieux c'est ; pour les pertes, plus c'est bas mieux c'est.")

# ---------------------------------------------------------------- détail d'un run
st.subheader("Le détail d'un entraînement")
sel = st.selectbox("Entraînement", names, index=names.index("gmu_s42") if "gmu_s42" in names else 0)
r = main[main.Run == sel].iloc[0]
raw = runs[runs.run_id == r.run_id].iloc[0]
c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    st.markdown("**⚙️ Réglages principaux**")
    keys = {"params.variant.fusion": "Fusion", "params.train.lr": "Taux d'apprentissage",
            "params.train.batch_size": "Taille de lot", "params.train.epochs": "Époques max",
            "params.model.modality_dropout.image": "Retrait image", "params.model.modality_dropout.meteo":
            "Retrait météo", "params.pos_weight": "Poids des cas de stress"}
    st.dataframe(pd.DataFrame([{"Réglage": v, "Valeur": raw.get(k)} for k, v in keys.items() if k in raw]),
                 hide_index=True)
with c2.container(border=True):
    st.markdown("**🔖 Traçabilité**")
    st.markdown(f"- Commit Git : `{raw['tags.git_commit'][:10]}`\n"
                f"- Code modifié localement : {'non ✅' if raw['tags.git_dirty'] == 'False' else 'oui ⚠️'}\n"
                f"- Données (empreinte des splits) : `{str(raw.get('tags.data_splits_md5', ''))[:10]}`\n"
                f"- État du pipeline (dvc.lock) : `{raw['tags.dvc_lock_md5'][:10]}`\n"
                f"- Identifiant MLflow : `{r.run_id[:10]}…`")
with c3.container(border=True):
    st.markdown("**🏁 Scores**")
    st.metric("AUC-PR validation (meilleure époque)", fr(r["AUC-PR validation"], 3))
    st.metric("AUC-PR test", fr(r["AUC-PR test"], 3) if pd.notna(r["AUC-PR test"]) else "—")

arts = mlflow_artifacts(r.run_id)
st.markdown("**📁 Fichiers enregistrés avec ce run** : " + ", ".join(f"`{a}`" for a in arts))
a1, a2 = st.columns([2, 1])
png = next((a for a in arts if a.endswith(".png")), None)
if png:
    a1.image(mlflow_artifact_file(r.run_id, png), caption="Courbes enregistrées par MLflow", use_container_width=True)
cm = next((a for a in arts if "confusion" in a), None)
if cm:
    m = json.loads(open(mlflow_artifact_file(r.run_id, cm), encoding="utf-8").read())
    a2.markdown("**Matrice de confusion (test)**")
    a2.dataframe(pd.DataFrame({"Réponse : stress": [m["tp"], m["fp"]], "Réponse : sain": [m["fn"], m["tn"]]},
                              index=["Vrai stress", "Vrai sain"]))
