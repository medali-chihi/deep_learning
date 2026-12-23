"""Tâche 5 : évaluation approfondie, optimisation (Optuna), ablations, robustesse (test en direct), explicabilité,
modèle final et fiche modèle. Lecture seule de reports/t5/ et des modèles finaux models/t5/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.core import SHORT, fr, how_to_read, page_header, project, start_mlflow_ui
from src.t5.common import VARIANTS, auprc, batches, final_path, load_model, run_model
from src.t5.robustness import image_corruption, meteo_corruption, missing

cfg, _, _ = project()
OUT = Path(cfg["t5"]["out_dir"])
if not (OUT / "eval" / "metrics.json").exists():
    st.error("Résultats T5 absents : lancer `dvc repro` (étapes t5_*) ou `dvc pull`.")
    st.stop()


def rj(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


M = rj(OUT / "eval" / "metrics.json")
SEL = rj(OUT / "selection" / "selection.json") or {}
V = M["variants"]
ms = lambda d: f"{fr(d['mean'], 3)} ± {fr(d['std'], 3)}"  # noqa: E731

page_header("🔬 Évaluation approfondie (T5)",
            "Résultats consolidés : 5 graines, validation croisée par saison, intervalles de confiance et tests "
            "statistiques, recherche d'hyperparamètres équitable, ablations, robustesse et explications.")

c = st.columns(3)
fus, uni = M["fusion"], M["best_unimodal"]
t = M["tests"][uni]
with c[0].container(border=True, height=170):
    st.markdown(f"**🏆 Modèle final : {SHORT.get(SEL.get('variant'), '?')}**  \nChoisi sur la validation croisée "
                f"par saison, la robustesse et la latence (le test n'entre pas dans le choix).")
with c[1].container(border=True, height=170):
    b = t["bootstrap_apparie"]
    st.markdown(f"**⚖️ GMU contre {SHORT[uni].lower()}**  \nΔ AUC-PR au test {b['diff']:+.3f} "
                f"[{b['lo']:+.3f} ; {b['hi']:+.3f}] ; McNemar p = {fr(t['mcnemar_ensemble']['p_value'], 3)}.")
with c[2].container(border=True, height=170):
    cv = (V[fus].get("cv_auprc") or {})
    st.markdown(f"**📅 Validation croisée (5 saisons)**  \nGMU {fr(cv.get('mean', np.nan), 3)}, "
                f"{SHORT[uni].lower()} {fr((V[uni].get('cv_auprc') or {}).get('mean', np.nan), 3)}.")

tabs = st.tabs(["A · Protocole", "B · Optuna", "C · Ablations", "D · Robustesse", "E · Explicabilité",
                "F · Modèle final"])

# ---------------------------------------------------------------- A
with tabs[0]:
    rows = [{"Modèle": SHORT[v], "AUC-PR test": ms(V[v]["auprc"]),
             "IC 95 %": f"[{fr(V[v]['ci95_auprc']['lo'], 3)} ; {fr(V[v]['ci95_auprc']['hi'], 3)}]",
             "ROC-AUC": ms(V[v]["roc_auc"]), "F1 stress": ms(V[v]["f1"]), "ECE": ms(V[v]["ece"]),
             "AUC-PR validation croisée": ms(V[v]["cv_auprc"]) if V[v].get("cv_auprc") else "—"} for v in VARIANTS]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    how_to_read(f"moyenne ± écart-type sur {len(M['seeds'])} graines ; l'intervalle de confiance vient de "
                f"{cfg['t5']['eval']['bootstrap']} rééchantillonnages du test (hasard = {fr(M['prevalence'], 3)}).")
    st.image(str(OUT / "eval" / "cv_by_season.png"))
    how_to_read("chaque groupe de barres = une saison mise de côté ; trait noir = score du hasard pour cette saison.")
    c1, c2 = st.columns(2)
    c1.image(str(OUT / "eval" / "roc_pr.png"))
    c2.image(str(OUT / "eval" / "reliability.png"))
    with st.expander("Tests statistiques et analyse d'erreurs (texte complet)"):
        st.markdown((OUT / "eval" / "protocol.md").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- B
with tabs[1]:
    v = st.radio("Variante", VARIANTS, format_func=SHORT.get, horizontal=True, key="hpo_v")
    best = rj(OUT / "hpo" / f"{v}_best.json")
    if best:
        st.markdown(f"**{best['n_trials']} essais** (même budget pour chaque variante) : {best['n_complete']} "
                    f"terminés, {best['n_pruned']} élagués. Meilleur : essai {best['best_trial']}, AUC-PR validation "
                    f"**{fr(best['best_value'], 3)}**.")
        c1, c2 = st.columns(2)
        c1.image(str(OUT / "hpo" / f"{v}_history.png"))
        if (OUT / "hpo" / f"{v}_importance.png").exists():
            c2.image(str(OUT / "hpo" / f"{v}_importance.png"))
        st.dataframe(pd.DataFrame({"hyperparamètre": list(best["params"]),
                                   "valeur retenue": [str(x) for x in best["params"].values()]}), hide_index=True)
    sens = rj(OUT / "sensitivity" / "gmu.json")
    if sens and v == "gmu":
        d = pd.DataFrame(sens["rows"]).groupby("value").val_auprc.agg(["mean", "std"]).reset_index()
        st.markdown(f"**Sensibilité de la GMU à `{sens['param']}`** (autres hyperparamètres fixés, 3 graines)")
        st.dataframe(d.round(3), hide_index=True)
    if st.button("Ouvrir l'interface MLflow (expérience projet7-t5-hpo)"):
        st.markdown(f"MLflow : http://127.0.0.1:{start_mlflow_ui()}")

# ---------------------------------------------------------------- C
with tabs[2]:
    files = sorted((OUT / "ablation").glob("*.json"))
    if files:
        ab = pd.DataFrame([dict(r, config=json.loads(f.read_text())["config"]) for f in files
                           for r in json.loads(f.read_text())["rows"]])
        order = list(cfg["t5"]["ablation"]["configs"])
        g = ab.groupby(["config", "split"]).auprc.agg(["mean", "std"]).unstack("split")
        ref = g.loc["complet"]
        tab = pd.DataFrame({"validation": g[("mean", "val")].map("{:.3f}".format) + " ± " +
                            g[("std", "val")].map("{:.3f}".format),
                            "test": g[("mean", "test")].map("{:.3f}".format) + " ± " +
                            g[("std", "test")].map("{:.3f}".format),
                            "Δ test vs complet": (g[("mean", "test")] - ref[("mean", "test")]).map("{:+.3f}".format)})
        st.dataframe(tab.reindex([o for o in order if o in tab.index]))
        how_to_read("un seul composant change à la fois par rapport au modèle complet (GMU optimisée) ; "
                    "Δ négatif = le composant retiré était utile.")

# ---------------------------------------------------------------- D
with tabs[3]:
    for i in range(3):
        if (OUT / "robustness" / f"robustness_{i}.png").exists():
            st.image(str(OUT / "robustness" / f"robustness_{i}.png"))
    st.image(str(OUT / "robustness" / "mismatch.png"))
    st.subheader("Test de robustesse en direct")
    R = cfg["t5"]["robustness"]
    kinds = {"Image absente": ("missing", "image", R["missing_rates"]),
             "Météo absente": ("missing", "meteo", R["missing_rates"]),
             **{f"Image : {k}": ("image", k, lv) for k, lv in R["image"].items()},
             **{f"Météo : {k}": ("meteo", k, lv) for k, lv in R["meteo"].items()}}
    c1, c2 = st.columns(2)
    kind = c1.selectbox("Perturbation", list(kinds))
    k, arg, levels = kinds[kind]
    level = c2.select_slider("Intensité", levels, value=levels[len(levels) // 2])

    @st.cache_resource(show_spinner="Chargement des modèles finaux…")
    def final_models():
        return {v: load_model(final_path(cfg, v, cfg["t5"]["seeds"][0]))[0] for v in VARIANTS}

    @st.cache_resource(show_spinner=False)
    def test_batch():
        ds, bl = batches(cfg, "test", ("image", "meteo"), batch_size=1024)
        return ds.items.label.to_numpy(), bl
    y, bl = test_batch()
    rng = np.random.default_rng(0)
    tf = {"missing": missing, "image": image_corruption, "meteo": meteo_corruption}[k]
    rows = []
    for v, m in final_models().items():
        clean = auprc(y, run_model(m, bl)["p"])
        pert = auprc(y, run_model(m, bl, tf(arg, level, rng))["p"])
        rows.append({"Modèle": SHORT[v], "AUC-PR propre": round(clean, 3), "AUC-PR perturbé": round(pert, 3),
                     "Variation": f"{pert - clean:+.3f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    how_to_read("modèles finaux (graine 42) sur le test 2024-25 ; la perturbation est appliquée maintenant, en direct.")

# ---------------------------------------------------------------- E
with tabs[4]:
    X = OUT / "xai"
    st.image(str(X / "shapley.png"))
    how_to_read("valeur de Shapley d'une modalité = ce qu'elle ajoute au logit de stress, en moyenne sur les ordres "
                "d'ajout des deux sources ; calcul exact avec les 4 combinaisons présentes / absentes.")
    em = pd.read_csv(X / "emap.csv").groupby("variant")[["auprc_modele", "auprc_emap", "r2_additif"]].mean()
    st.dataframe(em.round(3))
    how_to_read("EMAP retire toute interaction entre image et météo ; si son score égale celui du modèle, le modèle "
                "se comporte comme une somme de deux contributions indépendantes.")
    st.image(str(X / "gallery.png"))
    c1, c2 = st.columns(2)
    c1.image(str(X / "fidelity.png"))
    c2.image(str(X / "sanity.png"))
    st.image(str(X / "importance.png"))
    st.image(str(X / "permutation.png"))

# ---------------------------------------------------------------- F
with tabs[5]:
    if (OUT / "selection" / "selection.md").exists():
        st.markdown((OUT / "selection" / "selection.md").read_text(encoding="utf-8"))
    if (OUT / "MODEL_CARD.md").exists():
        with st.expander("📄 Fiche modèle (model card)", expanded=True):
            st.markdown((OUT / "MODEL_CARD.md").read_text(encoding="utf-8"))
