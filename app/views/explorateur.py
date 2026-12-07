"""Essayer le modèle : exemples guidés ou choix libre, verdict, réponse des 5 modèles, porte GMU, données d'entrée."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.core import (
    NAMES,
    NEUTRAL,
    SHORT,
    SPLIT_NAMES,
    SPLIT_SEASONS,
    STRESS,
    fr,
    how_to_read,
    load_sample,
    models,
    ndvi_array,
    page_header,
    pal,
    project,
    rgb_array,
    split_predictions,
)

cfg, splits, sites = project()
P = pal()
SERIES = P["series"]
lab = cfg["alignment"]["label"]
RAIN_MAX = lab["rain_threshold_mm"]
VARIANTS = cfg["train"]["variants"]
MAIN = "gmu"

page_header("🔬 Essayer le modèle",
            "Choisissez un exemple réel : vous verrez ce que le modèle a reçu, ce qu'il répond, et la bonne réponse.")
if not models():
    st.error("Aucun modèle trouvé : lancer `dvc pull` (ou `dvc repro`) puis recharger la page.")
    st.stop()


def frame(split: str, drop: tuple) -> pd.DataFrame:
    """Une ligne par exemple du jeu, avec les prédictions de chaque variante."""
    pr = split_predictions(split, drop)
    df = splits[splits.split == split].set_index("sample_id").loc[pr["sample_id"]].reset_index()
    for v in VARIANTS:
        if pr[v] is not None:
            df[f"p_{v}"], df[f"pred_{v}"], df[f"votes_{v}"] = pr[v]["p"], pr[v]["pred"], pr[v]["votes"]
            if pr[v]["gate"] is not None:
                df["gate"] = pr[v]["gate"]
    return df, pr


# ---------------------------------------------------------------- choix de l'exemple
mode = st.radio("Comment choisir l'exemple ?", ["⭐ Exemples guidés (recommandé)", "🧭 Choisir parcelle et date"],
                horizontal=True)
drop_label = st.radio("🧪 Expérience : retirer une source d'information au modèle",
                      ["Aucune (le modèle voit tout)", "Retirer l'image (comme un ciel couvert)",
                       "Retirer la météo"], horizontal=True,
                      help="Les modèles de fusion remplacent la source retirée par un « jeton » appris.")
drop = {"Retirer l'image (comme un ciel couvert)": ("image",), "Retirer la météo": ("meteo",)}.get(drop_label, ())

if mode.startswith("⭐"):
    split = "test"
    df, pr = frame(split, ())                         # les exemples sont choisis sur les prédictions complètes
    g = df[f"pred_{MAIN}"] if f"pred_{MAIN}" in df else pd.Series(0, index=df.index)
    m = df["pred_meteo_only"] if "pred_meteo_only" in df else pd.Series(0, index=df.index)
    cases = []

    def add(title, why, sub, key, asc):
        if len(sub):
            cases.append((title, why, sub.sort_values(key, ascending=asc).iloc[0]["sample_id"]))

    add("✅ Un stress bien détecté par la fusion GMU",
        "La parcelle est vraiment en stress et la GMU l'a trouvé.", df[(df.label == 1) & (g == 1)], f"p_{MAIN}", False)
    add("❌ Un stress manqué par la GMU mais trouvé par la météo seule",
        "Le cas typique qui explique pourquoi la météo seule gagne sur le test.",
        df[(df.label == 1) & (g == 0) & (m == 1)], "p_meteo_only", False)
    add("⚠️ Une fausse alerte",
        "Pas de stress en réalité, mais la GMU a dit « stress ».", df[(df.label == 0) & (g == 1)], f"p_{MAIN}", False)
    add("🟢 Une parcelle saine bien reconnue",
        "Pas de stress, et tous les modèles sont d'accord.",
        df[(df.label == 0) & (df[[f"pred_{v}" for v in VARIANTS if f"pred_{v}" in df]].sum(1) == 0)],
        f"p_{MAIN}", True)
    add("☁️ Une image en partie nuageuse",
        "Les pixels nuageux sont masqués (en rose) ; le modèle s'appuie davantage sur la météo.",
        df[df.valid_frac < 1], "valid_frac", True)
    labels = [c[0] for c in cases]
    pick = st.selectbox("Exemple", labels)
    title, why, sid = cases[labels.index(pick)]
    st.caption(f"{why} Exemples tirés du **jeu de test** (saison {SPLIT_SEASONS['test']}, jamais vue à "
               "l'entraînement).")
else:
    c1, c2, c3 = st.columns([1.3, 1, 1])
    split = c1.selectbox("Jeu", list(SPLIT_NAMES), format_func=lambda s: f"{SPLIT_NAMES[s]} ({SPLIT_SEASONS[s]})",
                         index=2)
    d = splits[splits.split == split]
    st_site = d.groupby("site_id")["label"].agg(["size", "sum"])
    site = c2.selectbox("Parcelle", st_site.index, format_func=lambda s: f"{s} ({st_site.loc[s, 'sum']} stress)")
    dd = d[d.site_id == site].sort_values("date")
    date = c3.selectbox("Date de l'image", dd["date"],
                        format_func=lambda x: x + ("  🔴" if dd.set_index("date").loc[x, "label"] else ""))
    sid = dd.set_index("date").loc[date, "sample_id"]
    if split == "train":
        st.warning("Exemple vu pendant l'entraînement : les réponses y sont forcément bonnes. Le test donne la vraie "
                   "mesure.", icon="⚠️")

df, pr = frame(split, drop)
row = df.set_index("sample_id").loc[sid]
y = int(row["label"])
st.divider()
st.markdown(f"### Parcelle **{row['site_id']}** · image du **{row['date']}**")

# ---------------------------------------------------------------- verdict
c1, c2 = st.columns(2)
with c1.container(border=True):
    st.caption("✔️ LA BONNE RÉPONSE (calculée par la règle)")
    st.markdown(f"## {'🔴 STRESS' if y else '🟢 PAS DE STRESS'}")
    ok_ndmi = row["ndmi_mean"] < row["ndmi_threshold"]
    ok_rain = row["rain_window_mm"] < RAIN_MAX
    st.markdown(f"{'✅' if ok_ndmi else '❌'} Feuilles plus sèches que la normale du mois "
                f"(NDMI {fr(row['ndmi_mean'], 3)} {'<' if ok_ndmi else '≥'} {fr(row['ndmi_threshold'], 3)})  \n"
                f"{'✅' if ok_rain else '❌'} Peu de pluie sur {cfg['alignment']['window_days']} jours "
                f"({fr(row['rain_window_mm'], 0)} mm {'<' if ok_rain else '≥'} {RAIN_MAX} mm)")
with c2.container(border=True):
    st.caption(f"🧠 RÉPONSE DU MODÈLE RETENU : {NAMES[MAIN].upper()}")
    if pr.get(MAIN) is None:
        st.markdown("## —")
    else:
        p, pred = float(row[f"p_{MAIN}"]), int(row[f"pred_{MAIN}"])
        st.markdown(f"## {'🔴 STRESS' if pred else '🟢 PAS DE STRESS'}")
        st.markdown(f"Probabilité de stress : **{round(100 * p)} %**  \n"
                    f"{'✅ **Bonne réponse**' if pred == y else '❌ **Erreur**'}"
                    + (f" · source retirée : **{'image' if drop == ('image',) else 'météo'}**" if drop else ""))

# ---------------------------------------------------------------- 5 modèles
st.markdown("#### Et les 5 modèles ?")
cols = st.columns(len(VARIANTS))
for col, v in zip(cols, VARIANTS):
    with col.container(border=True):
        st.caption(SHORT[v])
        if pr.get(v) is None:
            st.markdown("**—**  \nsource retirée")
            continue
        pred = int(row[f"pred_{v}"])
        thr = round(100 * float(pr[v]["thr"].mean()))
        st.markdown(f"**{'🔴 stress' if pred else '🟢 sain'}** · {round(100 * float(row[f'p_{v}']))} %  \n"
                    f"<span style='opacity:.7;font-size:0.85rem'>seuil : {thr} %</span>  \n"
                    f"{'✅ juste' if pred == y else '❌ erreur'}", unsafe_allow_html=True)
how_to_read(f"chaque modèle est entraîné {len(cfg['train']['seeds'])} fois ; le pourcentage est sa probabilité "
            "moyenne de stress. Il ne dit « stress » que si elle dépasse son **seuil**, choisi sur la validation : un "
            "modèle peut donc dire « sain » à 70 % si son seuil est à 80 %.")

# ---------------------------------------------------------------- porte GMU
if "gate" in row and pr.get(MAIN) is not None and not np.isnan(row["gate"]):
    z = float(row["gate"])
    st.markdown("#### Sur quoi la fusion GMU s'est-elle appuyée ?")
    gd = pd.DataFrame({"source": ["🛰️ Image", "🌦️ Météo"], "part": [z, 1 - z], "ordre": [0, 1]})
    bar = alt.Chart(gd).mark_bar(height=34, stroke=P["surface"], strokeWidth=2).encode(
        x=alt.X("part:Q", stack="normalize", axis=None),
        color=alt.Color("source:N", scale=alt.Scale(domain=["🛰️ Image", "🌦️ Météo"], range=SERIES[:2]),
                        legend=alt.Legend(orient="top", title=None)),
        order="ordre:Q", tooltip=[alt.Tooltip("source:N", title="Source"),
                                  alt.Tooltip("part:Q", title="Part", format=".0%")])
    txt = alt.Chart(gd).mark_text(color="white", fontWeight="bold", fontSize=14).encode(
        x=alt.X("part:Q", stack="normalize", bandPosition=0.5), detail="source:N", order="ordre:Q",
        text=alt.Text("part:Q", format=".0%"))
    st.altair_chart((bar + txt).properties(height=70), use_container_width=True)
    how_to_read("la porte z de la GMU, calculée pour cet exemple. Sur le test, elle donne en moyenne plus de poids "
                "à la météo quand il y a du stress.")

# ---------------------------------------------------------------- données d'entrée
st.markdown("#### Ce que le modèle a reçu")
s = load_sample(row["sample_file"])
a, b, m = st.columns([1, 1, 2.1])
a.image(rgb_array(s), caption="Image en couleurs naturelles (rose = nuage masqué)", use_container_width=True)
b.image(ndvi_array(s), caption="Vigueur de la végétation (NDVI) : plus c'est vert foncé, plus la plante est dense",
        use_container_width=True)
f = s["features"]
days = pd.date_range(row["meteo_start"], row["meteo_end"])[: len(s["meteo"])]
met = pd.DataFrame({"jour": days, **{k: s["meteo"][:, f.index(k)] for k in f}})
met["cumul"] = met["PRECTOTCORR"].cumsum()
base = alt.Chart(met).encode(x=alt.X("jour:T", title=None, axis=alt.Axis(format="%d %b")))
rain = base.mark_bar(color=SERIES[0], cornerRadiusEnd=2).encode(
    y=alt.Y("PRECTOTCORR:Q", title="Pluie (mm/jour)"),
    tooltip=[alt.Tooltip("jour:T", title="Jour", format="%d/%m/%Y"),
             alt.Tooltip("PRECTOTCORR:Q", title="Pluie (mm)", format=".1f")]).properties(height=120)
cum = (base.mark_line(color=SERIES[0], strokeWidth=2).encode(
    y=alt.Y("cumul:Q", title="Pluie cumulée (mm)"),
    tooltip=[alt.Tooltip("jour:T", title="Jour", format="%d/%m/%Y"),
             alt.Tooltip("cumul:Q", title="Cumul (mm)", format=".1f")])
       + alt.Chart(pd.DataFrame({"y": [RAIN_MAX]})).mark_rule(color=STRESS, strokeDash=[5, 4]).encode(y="y:Q")
       + alt.Chart(pd.DataFrame({"y": [RAIN_MAX], "t": [f"seuil {RAIN_MAX} mm"], "jour": [days[0]]}))
       .mark_text(color=STRESS, align="left", dy=-7, fontSize=11).encode(x="jour:T", y="y:Q", text="t:N")
       ).properties(height=120)
temp = (base.mark_area(color=SERIES[1], opacity=0.25).encode(
    y=alt.Y("T2M_MIN:Q", title="Température (°C)"), y2="T2M_MAX:Q")
        + base.mark_line(color=SERIES[1], strokeWidth=2).encode(
    y="T2M:Q", tooltip=[alt.Tooltip("jour:T", title="Jour", format="%d/%m/%Y"),
                        alt.Tooltip("T2M_MIN:Q", title="Min", format=".1f"),
                        alt.Tooltip("T2M:Q", title="Moyenne", format=".1f"),
                        alt.Tooltip("T2M_MAX:Q", title="Max", format=".1f")])).properties(height=110)
with m:
    st.altair_chart(alt.vconcat(rain, cum, temp, spacing=6).resolve_scale(x="shared"), use_container_width=True)
how_to_read(f"la météo des {cfg['alignment']['window_days']} jours **avant** l'image : pluie par jour, pluie "
            "cumulée (la ligne rouge est le seuil du label) et température (bande = min-max, ligne = moyenne).")

# ---------------------------------------------------------------- saison
with st.expander(f"📈 Toute la saison de la parcelle {row['site_id']}"):
    sea = df[(df.site_id == row["site_id"])].sort_values("date").assign(date=lambda x: pd.to_datetime(x.date))
    stress_days = sea[sea.label == 1][["date"]]
    shade = alt.Chart(stress_days).mark_rule(color=STRESS, opacity=0.25, strokeWidth=10).encode(x="date:T")
    xb = alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y"))
    nd = (shade + alt.Chart(sea).mark_line(color=SERIES[2], strokeWidth=2, point=alt.OverlayMarkDef(size=60))
          .encode(x=xb, y=alt.Y("ndmi_mean:Q", title="NDMI"),
                  tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y", title="Date"),
                           alt.Tooltip("ndmi_mean:Q", format=".3f", title="NDMI"),
                           alt.Tooltip("ndmi_threshold:Q", format=".3f", title="Seuil du mois")])
          + alt.Chart(sea).mark_line(color=NEUTRAL, strokeDash=[5, 4], interpolate="step-after")
          .encode(x=xb, y="ndmi_threshold:Q")).properties(height=140, title="Humidité des feuilles (NDMI) et seuil "
                                                                                 "du mois (pointillés)")
    rn = (shade + alt.Chart(sea).mark_bar(color=SERIES[0], width=6).encode(
        x=xb, y=alt.Y("rain_window_mm:Q", title="Pluie 30 j (mm)"),
        tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y", title="Date"),
                 alt.Tooltip("rain_window_mm:Q", format=".0f", title="Pluie 30 j (mm)")])
          + alt.Chart(pd.DataFrame({"y": [RAIN_MAX]})).mark_rule(color=STRESS, strokeDash=[5, 4]).encode(y="y:Q")
          ).properties(height=120, title=f"Pluie des 30 jours précédents (seuil {RAIN_MAX} mm en rouge)")
    shown = [v for v in (MAIN, "meteo_only", "image_only") if pr.get(v) is not None]
    long = sea.melt(id_vars=["date"], value_vars=[f"p_{v}" for v in shown], var_name="v", value_name="p")
    long["modèle"] = long["v"].str[2:].map(SHORT)
    dom = [SHORT[v] for v in VARIANTS]
    pp = (shade + alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(
        x=xb, y=alt.Y("p:Q", title="P(stress)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("modèle:N", scale=alt.Scale(domain=dom, range=SERIES[: len(dom)]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y", title="Date"), alt.Tooltip("modèle:N", title="Modèle"),
                 alt.Tooltip("p:Q", format=".0%", title="P(stress)")])).properties(
        height=170, title="Probabilité de stress donnée par les modèles")
    st.altair_chart(alt.vconcat(nd, rn, pp, spacing=10).resolve_scale(x="shared"), use_container_width=True)
    how_to_read("les bandes rouges verticales marquent les dates réellement en stress. Un bon modèle monte quand "
                "le NDMI passe sous le seuil et que la pluie est faible.")
