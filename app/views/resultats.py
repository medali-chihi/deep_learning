"""Résultats (tâche 4) : scores au test, validation vs test, modalité retirée, porte GMU, explications."""
import altair as alt
import pandas as pd
import streamlit as st

from app.core import NAMES, SHORT, fr, how_to_read, page_header, pal, project, results, variant_scale

cfg, splits, _ = project()
P = pal()
SERIES = P["series"]
res = results()
mt, sc = res["metrics"], res["scores"]
if not mt or sc.empty:
    st.error("Résultats absents : lancer `dvc repro` (étapes train et evaluate) ou `dvc pull`.")
    st.stop()
V = mt["variants"]
VARIANTS = cfg["train"]["variants"]
prev = mt["test_prevalence"]
n_pos = int(round(prev * mt["n_test"]))
MULTI = [v for v in VARIANTS if len(cfg["model"]["variants"][v]["modalities"]) > 1]
scale = variant_scale(cfg)

page_header("🏁 Résultats",
            f"Les 5 modèles ont été évalués <b>une seule fois</b> sur une saison qu'ils n'avaient jamais vue "
            f"(2024-25 : {mt['n_test']} exemples, dont {n_pos} en stress).")

# ---------------------------------------------------------------- à retenir
best = max(VARIANTS, key=lambda v: V[v]["test_auprc"]["mean"])
fus_val = [V[v]["val_auprc"]["mean"] for v in MULTI]
g = (mt.get("gmu_gate") or {}).get("gmu")
c = st.columns(3)
with c[0].container(border=True, height=175):
    st.markdown(f"**🥇 Meilleur au test : {NAMES[best].lower()}**  \nScore AUC-PR "
                f"**{fr(V[best]['test_auprc']['mean'])}**, contre {fr(prev)} pour un tirage au hasard.")
with c[1].container(border=True, height=175):
    st.markdown(f"**📉 La fusion gagnait en validation, pas au test**  \nValidation : {fr(min(fus_val))} à "
                f"{fr(max(fus_val))} pour les fusions. Au test, la GMU obtient {fr(V['gmu']['test_auprc']['mean'])}.")
with c[2].container(border=True, height=175):
    gmu = V["gmu"]
    st.markdown("**🔗 La fusion utilise bien les deux sources**  \nSi on retire l'image ou la météo à la GMU, son "
                f"score tombe à {fr(gmu['test_auprc_sans_image']['mean'])} ou "
                f"{fr(gmu['test_auprc_sans_meteo']['mean'])}.")

# ---------------------------------------------------------------- score principal
st.subheader("1. Le score principal sur le test")
d = sc.assign(modèle=sc["variant"].map(SHORT))
agg = d.groupby("modèle", sort=False)["test_auprc"].agg(["mean", "std"]).reset_index()
agg["low"], agg["high"] = agg["mean"] - agg["std"], agg["mean"] + agg["std"]
agg["étiquette"] = agg["mean"].map(fr)
order = [SHORT[v] for v in VARIANTS]
x = alt.X("modèle:N", sort=order, title=None, axis=alt.Axis(labelAngle=0))
bars = alt.Chart(agg).mark_bar(cornerRadiusEnd=4, size=46, opacity=0.9).encode(
    x=x, y=alt.Y("mean:Q", title="AUC-PR au test", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("modèle:N", scale=scale, legend=None),
    tooltip=[alt.Tooltip("modèle:N", title="Modèle"), alt.Tooltip("mean:Q", title="Moyenne", format=".3f"),
             alt.Tooltip("std:Q", title="Écart-type", format=".3f")])
err = alt.Chart(agg).mark_rule(color=P["ink"], strokeWidth=2).encode(x=x, y="low:Q", y2="high:Q")
pts = alt.Chart(d).mark_circle(size=70, color=P["ink"], opacity=0.8, stroke=P["surface"], strokeWidth=1.5).encode(
    x=x, y="test_auprc:Q", tooltip=[alt.Tooltip("modèle:N", title="Modèle"), alt.Tooltip("seed:N", title="Graine"),
                                    alt.Tooltip("test_auprc:Q", title="AUC-PR", format=".3f")])
lbl = alt.Chart(agg).mark_text(dy=-12, fontWeight="bold", fontSize=13, color=P["text"]).encode(
    x=x, y="high:Q", text="étiquette:N")
rnd = alt.Chart(pd.DataFrame({"y": [prev]})).mark_rule(strokeDash=[6, 4], color=P["text2"]).encode(y="y:Q")
rnd_t = alt.Chart(pd.DataFrame({"y": [prev], "t": [f"hasard = {fr(prev)}"]})).mark_text(
    align="left", dy=-7, color=P["text2"], fontSize=11).encode(y="y:Q", text="t:N", x=alt.value(4))
st.altair_chart((bars + err + pts + lbl + rnd + rnd_t).properties(height=340), use_container_width=True)
how_to_read("plus la barre est haute, mieux le modèle classe les vrais cas de stress en premier. Les points noirs "
            "sont les 3 entraînements (graines) et le trait vertical leur dispersion : un long trait = résultat "
            "instable. La ligne pointillée est le score d'un tirage au hasard.")

# ---------------------------------------------------------------- validation vs test
st.subheader("2. Validation (2023-24) contre test (2024-25)")
vt = pd.concat([d.groupby("modèle", sort=False)[col].mean().rename("score").reset_index().assign(jeu=jeu)
                for col, jeu in (("val_auprc", "Validation"), ("test_auprc", "Test"))])
ch = alt.Chart(vt).mark_bar(cornerRadiusEnd=4, stroke=P["surface"], strokeWidth=2).encode(
    x=alt.X("modèle:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("jeu:N", sort=["Validation", "Test"]),
    y=alt.Y("score:Q", title="AUC-PR", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("jeu:N", sort=["Validation", "Test"], scale=alt.Scale(domain=["Validation", "Test"],
                                                                          range=[SERIES[0], SERIES[1]]),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("modèle:N", title="Modèle"), alt.Tooltip("jeu:N", title="Jeu"),
             alt.Tooltip("score:Q", title="AUC-PR", format=".3f")])
st.altair_chart(ch.properties(height=300), use_container_width=True)
how_to_read("en bleu le score sur la saison de validation (qui a servi à choisir la meilleure époque et le seuil), "
            "en orange sur la saison de test. Les fusions perdent beaucoup en passant d'une saison à l'autre ; la "
            "météo seule est la plus stable.")

# ---------------------------------------------------------------- modalité retirée
st.subheader("3. Que se passe-t-il si on retire une source ?")
c1, c2 = st.columns([1.6, 1])
rows = []
for v in MULTI:
    for key, lab in [("test_auprc", "Complet"), ("test_auprc_sans_image", "Sans image"),
                     ("test_auprc_sans_meteo", "Sans météo")]:
        if key in V[v]:
            rows.append({"modèle": SHORT[v], "condition": lab, "score": V[v][key]["mean"]})
cond = ["Complet", "Sans image", "Sans météo"]
ch = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=4, stroke=P["surface"], strokeWidth=2).encode(
    x=alt.X("modèle:N", sort=[SHORT[v] for v in MULTI], title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("condition:N", sort=cond), y=alt.Y("score:Q", title="AUC-PR au test"),
    color=alt.Color("condition:N", sort=cond, scale=alt.Scale(domain=cond, range=SERIES[:3]),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("modèle:N", title="Modèle"), alt.Tooltip("condition:N", title="Condition"),
             alt.Tooltip("score:Q", title="AUC-PR", format=".3f")])
with c1:
    st.altair_chart(ch.properties(height=290), use_container_width=True)
    how_to_read("si le score chute quand on retire une source, c'est que le modèle s'en servait vraiment.")
if g:
    with c2.container(border=True):
        st.markdown("**🔀 La porte de la GMU au test**")
        st.metric("Part donnée à l'image, cas de stress", f"{round(100 * g['gate_stress'])} %")
        st.metric("Part donnée à l'image, cas sains", f"{round(100 * g['gate_non_stress'])} %")
        st.caption("Face au stress, la GMU s'appuie davantage sur la météo : elle a appris que la sécheresse se "
                   "voit d'abord dans la pluie et l'humidité du sol.")

# ---------------------------------------------------------------- pourquoi
st.subheader("4. Pourquoi la fusion ne gagne-t-elle pas au test ?")
by_season = 100 * splits.groupby("season")["label"].mean()
reasons = [
    ("📅 Une seule saison pour valider et une seule pour tester",
     f"Les saisons sont très différentes (de {fr(by_season.min(), 1)} % à {fr(by_season.max(), 1)} % de stress). "
     "Ce que la fusion a appris à reconnaître en "
     "2023-24 ne se retrouve pas forcément en 2024-25."),
    (f"🔢 Seulement {n_pos} cas de stress au test",
     "Quelques erreurs suffisent à faire varier fortement le score : la GMU varie de "
     f"±{fr(V['gmu']['test_auprc']['std'])} d'une graine à l'autre."),
    ("🎯 Un seuil qui ne se transpose pas",
     "Le seuil choisi sur la validation est trop strict au test : la concaténation, par exemple, a un bon classement "
     f"(ROC-AUC {fr(V['concat']['test_roc_auc']['mean'])}) mais un F1 de seulement "
     f"{fr(V['concat']['test_f1']['mean'])}."),
    ("🌧️ La pluie fait partie de la réponse",
     "La règle du label utilise la pluie : la météo « voit » directement la moitié de la réponse, ce qui avantage "
     "la météo seule."),
]
cols = st.columns(2)
for i, (t, txt) in enumerate(reasons):
    with cols[i % 2].container(border=True, height=150):
        st.markdown(f"**{t}**  \n{txt}")

# ---------------------------------------------------------------- détails
st.subheader("Détails")
with st.expander("📋 Tableau complet des scores (moyenne ± écart-type sur les 3 graines)"):
    def pm(v, k, nd=3):
        return f"{V[v][k]['mean']:.{nd}f} ± {V[v][k]['std']:.{nd}f}".replace(".", ",") if k in V[v] else "—"
    tab = pd.DataFrame([{"Modèle": NAMES[v], "AUC-PR (principal)": pm(v, "test_auprc"),
                         "ROC-AUC": pm(v, "test_roc_auc"),
                         "F1": pm(v, "test_f1"), "Rappel": pm(v, "test_recall"),
                         "Exactitude équilibrée": pm(v, "test_balanced_acc"),
                         "AUC-PR validation": pm(v, "val_auprc"),
                         "Paramètres": f"{int(V[v]['n_parameters']['mean']):,}".replace(",", " "),
                         "Temps / époque": f"{fr(V[v]['epoch_time_s']['mean'], 1)} s"} for v in VARIANTS])
    st.dataframe(tab, hide_index=True)

with st.expander("🧮 Matrices de confusion (somme des 3 graines)"):
    cols = st.columns(len(VARIANTS))
    for col, v in zip(cols, VARIANTS):
        s = sc[sc.variant == v][["tp", "fp", "fn", "tn"]].sum()
        col.markdown(f"**{SHORT[v]}**")
        col.dataframe(pd.DataFrame({"Réponse : stress": [int(s.tp), int(s.fp)],
                                    "Réponse : sain": [int(s.fn), int(s.tn)]},
                                   index=["Vrai stress", "Vrai sain"]))
    how_to_read("en haut à gauche les stress trouvés, en haut à droite les stress manqués, en bas à gauche les "
                "fausses alertes, en bas à droite les cas sains bien reconnus.")

with st.expander("📈 Courbes d'apprentissage"):
    cu = res["curves"]
    if not cu.empty:
        metric = st.radio("Courbe", ["val_auprc", "train_loss", "val_loss"], horizontal=True,
                          format_func={"val_auprc": "Score de validation (AUC-PR)", "train_loss": "Perte "
                                       "d'entraînement", "val_loss": "Perte de validation"}.get)
        cu = cu.assign(modèle=cu["variant"].map(SHORT), graine=cu["seed"].astype(str))
        ch = alt.Chart(cu).mark_line(strokeWidth=2).encode(
            x=alt.X("epoch:Q", title="Époque"), y=alt.Y(f"{metric}:Q", title=None),
            color=alt.Color("modèle:N", scale=scale, legend=None),
            strokeDash=alt.StrokeDash("graine:N", legend=alt.Legend(orient="top", title="Graine")),
            tooltip=[alt.Tooltip("modèle:N", title="Modèle"), alt.Tooltip("graine:N", title="Graine"),
                     alt.Tooltip("epoch:Q", title="Époque"), alt.Tooltip(f"{metric}:Q", format=".3f")]
        ).properties(width=200, height=170).facet(facet=alt.Facet("modèle:N", sort=order, title=None), columns=5)
        st.altair_chart(ch)
        how_to_read("une courbe par entraînement (trait plein, tirets, pointillés = les 3 graines). Les courbes "
                    "s'arrêtent quand l'early stopping a stoppé l'entraînement.")
