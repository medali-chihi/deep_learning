"""Démo interactive (Streamlit) : un échantillon, les prédictions des modèles entraînés, la porte GMU.

Lit uniquement les sorties du pipeline (data/processed, models/, reports/) : aucun recalcul des données,
aucun nouvel entraînement, aucun seuil propre à l'application (seuils lus dans la config et les modèles).

Lancer depuis la racine du projet :
    streamlit run app/demo.py
"""
import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                                   # les chemins de params.yaml sont relatifs à la racine
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.common import load_config
from src.data.dataset import MultimodalDataset, collate
from src.evaluate import load_model

CONFIG = os.environ.get("PROJET7_CONFIG", "configs/params.yaml")
SPLITS = {"test": "Test — saison 2024-25", "val": "Validation — saison 2023-24",
          "train": "Entraînement — saisons 2019-20 à 2022-23"}
DISPLAY = {"rgb_percentiles": (2, 98), "ndvi_range": (0.0, 0.8), "zoom_inches": 3.4}   # affichage seulement
MASK_COLOR = np.array([1.0, 0.0, 1.0])
STRESS_COLOR = "#d62728"


# ------------------------------------------------------------------ chargement (une fois par session serveur)
@st.cache_resource(show_spinner="Chargement des données et des modèles…")
def load_all():
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg["train"]["preload"] = False
    P = cfg["paths"]
    torch.set_num_threads(cfg["train"].get("num_threads", 4))
    models = {}
    for v in cfg["train"]["variants"]:
        for s in cfg["train"]["seeds"]:
            path = Path(P["models_dir"]) / f"{v}_s{s}.pt"
            if path.exists():
                models[(v, s)] = load_model(path)
    splits = pd.concat([pd.read_csv(Path(P["splits_dir"]) / f"{sp}.csv").assign(split=sp) for sp in SPLITS])
    datasets = {sp: MultimodalDataset(cfg, sp) for sp in SPLITS}
    sites = pd.read_csv(P["sites_csv"])
    mpath = Path(P["results_dir"]) / "metrics.json"
    metrics = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    return cfg, models, splits, datasets, sites, metrics


def predict(cfg, models, ds, indices, drop):
    """Probabilités [graines × échantillons], seuils (choisis sur la validation) et portes GMU par variante."""
    batch = collate([ds[i] for i in indices])
    out = {}
    with torch.no_grad():
        for v in cfg["train"]["variants"]:
            mods = cfg["model"]["variants"][v]["modalities"]
            seeds = [s for s in cfg["train"]["seeds"] if (v, s) in models]
            if not seeds or all(m in drop for m in mods):
                out[v] = None                                   # modèle sans aucune de ses modalités
                continue
            ps, thr, gates = [], [], []
            for s in seeds:
                model, ck = models[(v, s)]
                inputs, mask = dict(batch["inputs"]), dict(batch["mask"])
                for m in drop:
                    inputs[m], mask[m] = None, torch.zeros_like(mask[m])
                o = model(inputs, mask, batch.get("lengths"))
                ps.append(torch.sigmoid(o["logit"]).numpy())
                thr.append(ck["threshold"])
                if o["gate"] is not None:
                    gates.append(o["gate"].mean(1).numpy())
            out[v] = {"p": np.stack(ps), "thr": np.array(thr)[:, None], "seeds": seeds,
                      "gate": np.stack(gates) if gates else None}
    return out


# ------------------------------------------------------------------ figures
def fig_rgb(img, valid, channels):
    rgb = np.stack([img[channels.index(c)] for c in ("red", "green", "blue")], -1).astype(float)
    px = rgb[valid] if valid.any() else rgb.reshape(-1, 3)
    lo, hi = np.percentile(px, DISPLAY["rgb_percentiles"])
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    rgb[~valid] = 0.45 * rgb[~valid] + 0.55 * MASK_COLOR
    fig, ax = plt.subplots(figsize=(DISPLAY["zoom_inches"],) * 2)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title("Couleurs naturelles\n(magenta = pixel nuageux, masqué)", fontsize=9)
    ax.axis("off")
    return fig


def fig_ndvi(img, valid, channels):
    ndvi = np.ma.masked_where(~valid, img[channels.index("ndvi")])
    fig, ax = plt.subplots(figsize=(DISPLAY["zoom_inches"] * 1.15, DISPLAY["zoom_inches"]))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#bbbbbb")
    im = ax.imshow(ndvi, cmap=cmap, vmin=DISPLAY["ndvi_range"][0], vmax=DISPLAY["ndvi_range"][1],
                   interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("NDVI (vigueur de la végétation)\ngris = masqué", fontsize=9)
    ax.axis("off")
    return fig


def fig_meteo(meteo, feats, start, end, rain_max):
    days = pd.date_range(start, end)[: len(meteo)]
    f = {n: meteo[:, feats.index(n)] for n in feats}
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 5.2), sharex=True)
    ax = axes[0]
    ax.bar(days, f["PRECTOTCORR"], color="tab:blue", alpha=0.7, label="pluie / jour")
    ax.set_ylabel("mm / jour")
    ax2 = ax.twinx()
    ax2.plot(days, np.cumsum(f["PRECTOTCORR"]), color="navy", lw=2, label="cumul 30 j")
    ax2.axhline(rain_max, color=STRESS_COLOR, ls="--", lw=1.2)
    ax2.text(days[0], rain_max, f" seuil du label : {rain_max:g} mm", color=STRESS_COLOR, va="top", fontsize=8)
    ax2.set_ylabel("cumul (mm)")
    ax.set_title("Météo des 30 jours AVANT l'image (entrée du modèle)", fontsize=10)
    axes[1].fill_between(days, f["T2M_MIN"], f["T2M_MAX"], color="tab:orange", alpha=0.3, label="min – max")
    axes[1].plot(days, f["T2M"], color="tab:orange", label="moyenne")
    axes[1].set_ylabel("°C")
    axes[1].legend(fontsize=7, loc="upper left")
    axes[2].plot(days, f["GWETTOP"], color="saddlebrown", label="surface")
    axes[2].plot(days, f["GWETROOT"], color="darkgreen", label="racines")
    axes[2].set_ylabel("humidité sol (0-1)")
    axes[2].legend(fontsize=7, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_season(rows, preds, variants, rain_max):
    d = pd.to_datetime(rows["date"])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    ax = axes[0]
    ax.plot(d, rows["ndmi_mean"], "o-", color="tab:cyan", label="NDMI du patch")
    ax.step(d, rows["ndmi_threshold"], where="mid", color="gray", ls="--", label="seuil NDMI du mois")
    ax.set_ylabel("NDMI")
    ax2 = ax.twinx()
    ax2.bar(d, rows["rain_window_mm"], width=3, color="tab:blue", alpha=0.25, label="pluie 30 j")
    ax2.axhline(rain_max, color="tab:blue", ls=":", lw=1, label=f"seuil pluie {rain_max:g} mm")
    ax2.set_ylabel("pluie 30 j (mm)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.set_title("Ce qui définit le label : NDMI sous le seuil du mois ET peu de pluie", fontsize=10)
    for v in variants:
        if preds.get(v) is not None:
            axes[1].plot(d, preds[v]["p"].mean(0), "o-", label=v)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_ylabel("P(stress), moyenne des graines")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].set_title("Prédictions des modèles (bandes rouges = dates réellement en stress)", fontsize=10)
    for x in d[rows["label"].to_numpy() == 1]:
        for a in axes:
            a.axvspan(x - pd.Timedelta(days=2), x + pd.Timedelta(days=2), color=STRESS_COLOR, alpha=0.15, lw=0)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def show(fig, container=st):
    container.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ------------------------------------------------------------------ page
def prediction_table(cfg, preds, label, col):
    rows = []
    for v in cfg["train"]["variants"]:
        r = preds[v]
        mods = " + ".join(cfg["model"]["variants"][v]["modalities"])
        if r is None:
            rows.append({"Modèle": v, "Modalités": mods, "P(stress)": None, "Décision (graines)": "modalité masquée",
                         "Correct ?": ""})
            continue
        p, votes = float(r["p"][:, col].mean()), int((r["p"][:, col] >= r["thr"][:, 0]).sum())
        n = len(r["seeds"])
        decision = 1 if votes * 2 > n else 0
        rows.append({"Modèle": v, "Modalités": mods, "P(stress)": p,
                     "Décision (graines)": f"{'STRESS' if decision else 'pas de stress'} ({votes}/{n} stress)",
                     "Correct ?": "✅" if decision == label else "❌"})
    return pd.DataFrame(rows)


def main():
    st.set_page_config(page_title="Stress hydrique du blé", page_icon="🌾", layout="wide")
    cfg, models, splits, datasets, sites, metrics = load_all()
    lab = cfg["alignment"]["label"]
    rain_max = lab["rain_threshold_mm"]

    st.title("🌾 Stress hydrique du blé — nord-ouest tunisien")
    st.caption(f"Image Sentinel-2 + météo NASA POWER des {cfg['alignment']['window_days']} jours précédents · "
               f"{len(models)} modèles entraînés ({len(cfg['train']['variants'])} variantes × "
               f"{len(cfg['train']['seeds'])} graines) · tout est lu depuis les sorties du pipeline DVC")

    sb = st.sidebar
    split = sb.radio("Jeu de données", list(SPLITS), format_func=SPLITS.get)
    df = splits[splits.split == split]
    stats = df.groupby("site_id")["label"].agg(["size", "sum"])
    site = sb.selectbox("Site", stats.index.tolist(),
                        format_func=lambda s: f"{s} — {stats.loc[s, 'size']} dates, {stats.loc[s, 'sum']} en stress")
    rows = df[df.site_id == site].sort_values("date").reset_index(drop=True)
    date = sb.selectbox("Date de l'image", rows["date"].tolist(),
                        format_func=lambda d: d + ("  🔴 stress" if rows.set_index("date").loc[d, "label"] else ""))
    sb.markdown("**Simuler une modalité manquante**")
    drop = tuple(m for m, on in (("image", sb.checkbox("Masquer l'image (ex. ciel nuageux)")),
                                 ("meteo", sb.checkbox("Masquer la météo"))) if on)
    if len(drop) == 2:
        sb.error("Au moins une modalité doit rester.")
        drop = ()
    if split == "train":
        sb.warning("Échantillons vus pendant l'entraînement : les prédictions y sont optimistes. "
                   "Le jeu de test donne la vraie mesure.")
    if not models:
        st.error("Aucun modèle trouvé dans le dossier des modèles : lancer `dvc pull` ou `dvc repro`.")
        st.stop()

    ds = datasets[split]
    ds_index = {sid: i for i, sid in enumerate(ds.items["sample_id"])}
    row = rows.set_index("date").loc[date]
    col = rows.index[rows["date"] == date][0]
    preds = predict(cfg, models, ds, [ds_index[s] for s in rows["sample_id"]], drop)

    t1, t2, t3, t4 = st.tabs(["🔎 Échantillon", "📈 Saison du site", "🏁 Résultats globaux", "🗺️ Sites"])

    # ---------------------------------------------------------------- échantillon
    with t1:
        y = int(row["label"])
        c = st.columns(4)
        c[0].metric("Label (vérité construite)", "STRESS" if y else "pas de stress")
        c[1].metric("NDMI du patch", f"{row['ndmi_mean']:.3f}", f"seuil du mois : {row['ndmi_threshold']:.3f}",
                    delta_color="off")
        c[2].metric("Pluie sur 30 jours", f"{row['rain_window_mm']:.0f} mm", f"seuil : {rain_max:g} mm",
                    delta_color="off")
        c[3].metric("Pixels clairs", f"{100 * row['valid_frac']:.0f} %")
        ok_ndmi, ok_rain = row["ndmi_mean"] < row["ndmi_threshold"], row["rain_window_mm"] < rain_max
        st.markdown(f"**Règle du label** : NDMI < seuil du mois {'✅' if ok_ndmi else '❌'} **ET** "
                    f"pluie 30 j < {rain_max:g} mm {'✅' if ok_rain else '❌'} "
                    f"→ **{'stress' if y else 'pas de stress'}**. "
                    "Les bandes nir08 et swir16 qui servent au NDMI sont **retirées de l'entrée image** (anti-fuite) : "
                    "le modèle ne voit pas le NDMI.")

        with np.load(Path(cfg["paths"]["processed_samples"]) / row["sample_file"]) as z:
            img, valid, meteo = z["image"], z["valid"].astype(bool), z["meteo"]
            channels, feats = [str(x) for x in z["channels"]], [str(x) for x in z["meteo_features"]]
        a, b, m = st.columns([1, 1.15, 2.2])
        show(fig_rgb(img, valid, channels), a)
        show(fig_ndvi(img, valid, channels), b)
        show(fig_meteo(meteo, feats, row["meteo_start"], row["meteo_end"], rain_max), m)

        st.subheader("Prédictions des modèles")
        if drop:
            st.info(f"Modalité masquée : **{', '.join(drop)}** — les modèles multimodaux la remplacent par "
                    "le jeton appris « modalité absente ».")
        st.dataframe(prediction_table(cfg, preds, y, col), hide_index=True, use_container_width=True,
                     column_config={"P(stress)": st.column_config.ProgressColumn(
                         "P(stress), moyenne des graines", min_value=0.0, max_value=1.0, format="%.2f")})
        st.caption("Décision = vote des graines ; chaque graine utilise son propre seuil, choisi sur la validation.")

        g = preds.get("gmu")
        if g is not None and g["gate"] is not None:
            z_img = float(g["gate"][:, col].mean())
            st.subheader("Porte de la fusion GMU")
            st.progress(z_img, text=f"Part de l'image z = {z_img:.2f} · part de la météo 1 − z = {1 - z_img:.2f}")
            ref = metrics.get("gmu_gate", {}).get("gmu")
            if ref:
                st.caption(f"Moyennes sur tout le test : z = {ref['gate_stress']:.2f} pour les cas de stress, "
                           f"{ref['gate_non_stress']:.2f} pour les autres → face au stress, la GMU s'appuie "
                           "davantage sur la météo.")

    # ---------------------------------------------------------------- saison
    with t2:
        default = [v for v in ("gmu", "meteo_only", "image_only") if preds.get(v) is not None]
        chosen = st.multiselect("Modèles à afficher", [v for v in cfg["train"]["variants"] if preds.get(v)],
                                default=default)
        show(fig_season(rows, preds, chosen, rain_max))

    # ---------------------------------------------------------------- résultats
    with t3:
        res = Path(cfg["paths"]["results_dir"]) / "results.md"
        curves = Path(cfg["paths"]["results_dir"]) / "plots" / "learning_curves.png"
        st.markdown(res.read_text(encoding="utf-8") if res.exists()
                    else "Lancer `dvc repro` pour générer les résultats.")
        if curves.exists():
            st.image(str(curves), caption="Courbes d'apprentissage (une ligne par graine)")

    # ---------------------------------------------------------------- sites
    with t4:
        per_site = splits.groupby("site_id")["label"].agg(echantillons="size", stress="sum")
        tbl = sites.set_index("site_id").join(per_site)
        tbl["% stress"] = (100 * tbl["stress"] / tbl["echantillons"]).round(1)
        st.map(tbl.reset_index(), latitude="lat", longitude="lon", size=300)
        st.dataframe(tbl[["region", "lat", "lon", "cropland_frac", "origin", "echantillons", "stress", "% stress"]],
                     use_container_width=True)
        st.caption("origin = « replaced » : site de départ hors cultures (ville, forêt), remplacé par le carré "
                   "cropland le plus proche (ESA WorldCover).")


if __name__ == "__main__":
    main()
