"""Données (tâche 2) : parcelles, images, label, découpage, contrôles qualité, fiche de données."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.core import (
    NEUTRAL,
    ROOT,
    SPLIT_NAMES,
    SPLIT_SEASONS,
    data_reports,
    fr,
    how_to_read,
    page_header,
    pal,
    project,
    raw_s2_index,
)

cfg, splits, sites = project()
P = pal()
SERIES, LIGHT, SURF = P["series"], P["muted"], P["surface"]
REGION = {"beja": "Béja", "jendouba": "Jendouba"}
rep = data_reports()
s2 = raw_s2_index()
lab = cfg["alignment"]["label"]

page_header("🛰️ Les données collectées (tâche 2)",
            "Tout est téléchargé automatiquement depuis des sources publiques, contrôlé, puis transformé en "
            f"{len(splits)} exemples « image + météo + réponse ».")

t = st.tabs(["🗺️ Les parcelles", "🛰️ Les images", "🏷️ La réponse (label)", "✂️ Le découpage",
             "✅ Contrôles qualité", "📄 Fiche de données"])

# ---------------------------------------------------------------- parcelles
with t[0]:
    n_rep = int((sites["origin"] == "replaced").sum())
    regions = ", ".join(f"{n} à {REGION.get(r, r)}" for r, n in sites.region.value_counts().items())
    st.markdown(f"**{len(sites)} parcelles** ({regions}), "
                f"choisies avec la carte **ESA WorldCover** : au moins "
                f"{int(100 * cfg['sites_selection']['min_cropland_frac'])} % de cultures dans le carré de 640 m, et au "
                f"moins {fr(cfg['sites_selection']['min_spacing_km'], 0)} km entre deux parcelles.")
    if n_rep:
        st.warning(f"**{n_rep} des {len(cfg['sites'])} parcelles de départ n'étaient pas des cultures** "
                   "(en ville ou en forêt). Elles ont été remplacées automatiquement par le carré cultivé le plus "
                   "proche.", icon="🔎")
    per = splits.groupby("site_id")["label"].agg(["size", "mean"])
    m = sites.assign(color=sites["region"].map({"beja": SERIES[0], "jendouba": SERIES[1]}).fillna(NEUTRAL))
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.map(m, latitude="lat", longitude="lon", color="color", size=350, zoom=8)
        st.caption("🔵 Béja · 🟠 Jendouba")
    tbl = pd.DataFrame({
        "Parcelle": sites["site_id"], "Région": sites["region"].map(REGION).fillna(sites["region"]),
        "% de cultures": (100 * sites["cropland_frac"]).round(0).astype(int),
        "Origine": sites["origin"].map({"initial": "site de départ", "replaced": "remplacé", "new": "ajouté"})
        .fillna(sites["origin"]),
        "Exemples": sites["site_id"].map(per["size"]).fillna(0).astype(int),
        "% en stress": sites["site_id"].map(100 * per["mean"]).round(1)})
    c2.dataframe(tbl, hide_index=True, height=460)

# ---------------------------------------------------------------- images
with t[1]:
    if not s2.empty:
        kept = int((s2.status == "kept").sum())
        rej = int((s2.status == "rejected_cloud").sum())
        k = st.columns(3)
        k[0].metric("Images essayées", len(s2))
        k[1].metric("Images gardées", kept)
        k[2].metric("Écartées (nuages)", rej, f"{fr(100 * rej / len(s2), 1)} %", delta_color="off")
        st.markdown(f"Une image est écartée si plus de {int(100 * cfg['sentinel2']['max_patch_cloud_frac'])} % du "
                    "carré est couvert de nuages. Les pixels nuageux restants sont masqués.")
        d = s2.assign(statut=s2.status.map({"kept": "Gardée", "rejected_cloud": "Écartée (nuages)"})
                      .fillna("Autre")).groupby(["site_id", "statut"]).size().reset_index(name="images")
        order = d.groupby("site_id")["images"].sum().sort_values(ascending=False).index.tolist()
        ch = alt.Chart(d).mark_bar(cornerRadiusEnd=4, stroke=SURF, strokeWidth=2).encode(
            y=alt.Y("site_id:N", sort=order, title=None),
            x=alt.X("images:Q", title="Nombre d'images", stack=True),
            color=alt.Color("statut:N", title=None, scale=alt.Scale(domain=["Gardée", "Écartée (nuages)"],
                                                                    range=[SERIES[0], LIGHT]),
                            legend=alt.Legend(orient="top")),
            order=alt.Order("statut:N", sort="descending"),
            tooltip=[alt.Tooltip("site_id:N", title="Parcelle"), alt.Tooltip("statut:N", title="Statut"),
                     alt.Tooltip("images:Q", title="Images")]).properties(height=380)
        st.altair_chart(ch, use_container_width=True)
        how_to_read("une barre par parcelle ; la partie bleue = images utilisées, la partie grise = images "
                    "écartées à cause des nuages. Les parcelles plus nuageuses perdent plus d'images.")
    with st.expander("🔍 Une découverte pendant la collecte : la correction de réflectance"):
        st.markdown(
            "Les métadonnées du catalogue annonçaient qu'il fallait **retirer 0,1** à toutes les valeurs (offset "
            "des images récentes). On l'a vérifié sur l'**eau du barrage de Sidi Salem**, qui doit être presque "
            "noire dans l'infrarouge : les valeurs brutes y sont déjà proches de 0, pour toutes les années. "
            "Appliquer l'offset aurait donné des **réflectances négatives**, impossibles physiquement. "
            "Conclusion : réflectance = valeur brute × 0,0001, **sans offset**.")

# ---------------------------------------------------------------- label
with t[2]:
    st.markdown("Il n'existe pas de mesure de terrain du stress : la « bonne réponse » est construite par une règle "
                "simple, appliquée à chaque exemple.")
    with st.container(border=True):
        st.markdown(f"#### 🔴 Stress = 1 si les **deux** conditions sont vraies\n"
                    f"1. 🍃 **Les feuilles sont plus sèches que d'habitude pour ce mois** : NDMI sous le "
                    f"{lab['ndmi_percentile']}e percentile du mois (calculé sur les saisons d'entraînement seulement)\n"
                    f"2. 🌧️ **Il a peu plu** : moins de {lab['rain_threshold_mm']} mm sur les "
                    f"{cfg['alignment']['window_days']} jours précédents")
    c1, c2 = st.columns(2)
    thr = (rep.get("label") or {}).get("ndmi_threshold", {})
    if thr:
        months = {11: "nov.", 12: "déc.", 1: "janv.", 2: "févr.", 3: "mars", 4: "avr.", 5: "mai"}
        d = pd.DataFrame([{"mois": months.get(int(m), m), "seuil": v} for m, v in thr.items()])
        order = [months[m] for m in cfg["sentinel2"]["season_months"] if months.get(m) in set(d["mois"])]
        ch = alt.Chart(d).mark_bar(cornerRadiusEnd=4, color=SERIES[0]).encode(
            x=alt.X("mois:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("seuil:Q", title="Seuil de NDMI"),
            tooltip=[alt.Tooltip("mois:N", title="Mois"), alt.Tooltip("seuil:Q", title="Seuil", format=".3f")])
        c1.markdown("**Le seuil de sécheresse change selon le mois**")
        c1.altair_chart(ch.properties(height=280), use_container_width=True)
        with c1:
            how_to_read("en novembre le blé vient d'être semé (NDMI bas pour tout le monde) ; en mars-avril il est "
                        "en pleine croissance (NDMI haut). Un seuil par mois compare chaque parcelle à ce qui est "
                        "normal à cette période.")
    by_season = splits.groupby(["season", "split"])["label"].agg(["size", "sum"]).reset_index()
    by_season["%"] = 100 * by_season["sum"] / by_season["size"]
    by_season["jeu"] = by_season["split"].map(SPLIT_NAMES)
    ch = alt.Chart(by_season).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("season:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("%:Q", title="% d'exemples en stress"),
        color=alt.Color("jeu:N", title=None, scale=alt.Scale(domain=list(SPLIT_NAMES.values()), range=SERIES[:3]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("season:N", title="Saison"), alt.Tooltip("jeu:N", title="Jeu"),
                 alt.Tooltip("size:Q", title="Exemples"), alt.Tooltip("sum:Q", title="En stress"),
                 alt.Tooltip("%:Q", title="%", format=".1f")])
    c2.markdown("**Part de stress selon la saison**")
    c2.altair_chart(ch.properties(height=280), use_container_width=True)
    with c2:
        how_to_read("certaines saisons sont beaucoup plus sèches que d'autres. La saison de test (2024-25) a peu de "
                    "stress, ce qui la rend difficile.")
    with st.expander("🔄 Pourquoi la règle a été changée en cours de projet"):
        st.markdown("La première version utilisait **un seul seuil pour toute l'année** (30e percentile) et "
                    "**moins de 20 mm** de pluie. Résultat : seulement **4,9 %** de stress, **aucun cas dans le "
                    "test**, et le label suivait surtout le cycle de la plante (novembre toujours « sec ») plutôt "
                    "que le vrai manque d'eau. Avec un seuil par mois et 50 mm, on obtient "
                    f"**{fr(100 * splits.label.mean(), 1)} %** de stress, présent dans les trois jeux.")

# ---------------------------------------------------------------- découpage
with t[3]:
    st.markdown("Les exemples sont séparés **par saison complète** : le modèle est évalué sur des saisons qu'il n'a "
                "jamais vues, comme en conditions réelles.")
    cols = st.columns(3)
    for col, sp in zip(cols, SPLIT_NAMES):
        d = splits[splits.split == sp]
        with col.container(border=True):
            st.markdown(f"#### {SPLIT_NAMES[sp]}")
            st.caption(f"Saison(s) {SPLIT_SEASONS[sp]}")
            st.metric("Exemples", len(d), f"{int(d.label.sum())} en stress ({fr(100 * d.label.mean(), 1)} %)",
                      delta_color="off")
    st.markdown("#### 🛡️ Précautions contre la « triche » (fuite de données)")
    excl = ", ".join(cfg["alignment"]["image_bands_exclude"])
    for ok, txt in [
        (True, f"Les bandes **{excl}**, qui servent à calculer le NDMI (donc la réponse), sont **retirées de "
               "l'image** donnée au modèle."),
        (True, f"La météo s'arrête **la veille** de l'image : fenêtre [t − {cfg['alignment']['window_days']} j, "
               "t − 1 j]."),
        (True, "Les seuils du label et la normalisation sont calculés **sur l'entraînement uniquement**."),
        (True, "Aucune saison (donc aucun jour) n'est partagée entre entraînement, validation et test."),
    ]:
        st.markdown(f"{'✅' if ok else '❌'} {txt}")

# ---------------------------------------------------------------- contrôles
with t[4]:
    st.markdown("Le pipeline **s'arrête automatiquement** si un contrôle important échoue (fichier manquant, "
                "valeur impossible, doublon, fuite…).")
    cols = st.columns(2)
    for col, (key, title) in zip(cols, [("raw", "Données brutes"), ("processed", "Données préparées")]):
        checks = rep.get(key) or []
        n_ok = sum(c["ok"] for c in checks)
        with col:
            st.metric(f"{title} : contrôles réussis", f"{n_ok} / {len(checks)}")
            if checks:
                df = pd.DataFrame(checks)
                df["Résultat"] = df["ok"].map({True: "✅", False: "❌"})
                df["Bloquant"] = df["critical"].map({True: "oui", False: "non"})
                st.dataframe(df[["Résultat", "check", "detail", "Bloquant"]].rename(
                    columns={"check": "Contrôle", "detail": "Détail"}), hide_index=True, height=320)

# ---------------------------------------------------------------- fiche
with t[5]:
    card = ROOT / "data" / "DATA_CARD.md"
    st.markdown(Path(card).read_text(encoding="utf-8") if card.exists() else "Fiche absente.")
