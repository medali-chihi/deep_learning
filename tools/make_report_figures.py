"""Figures « données » du rapport final (reports/final/figures/).

  donnees.png   : (a) les 12 sites, (b) échantillons par saison et par classe, avec le découpage
  exemples.png  : un échantillon sain et un échantillon en stress (RGB, NDVI, pluie et humidité du sol)
Usage : python tools/make_report_figures.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
OUT = Path("reports/final/figures")


def donnees(cfg: dict) -> None:
    sites = pd.read_csv("data/raw/sites.csv")
    idx = pd.read_csv(cfg["paths"]["processed_index"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
    for reg, col, name in (("beja", BLUE, "Béja"), ("jendouba", ORANGE, "Jendouba")):
        s = sites[sites.region == reg]
        a.scatter(s.lon, s.lat, s=40, color=col, edgecolor="white", linewidth=1.5, label=name, zorder=3)
        for _, r in s.iterrows():
            a.annotate(r.site_id.split("_")[1], (r.lon, r.lat), xytext=(4, 3), textcoords="offset points",
                       fontsize=7, color=INK2)
    a.set_xlabel("longitude (°E)")
    a.set_ylabel("latitude (°N)")
    a.set_title("(a) 12 sites cultivés (WorldCover)", fontsize=9.5, color=INK, loc="left")
    a.grid(color=GRID, lw=0.6)
    a.legend(frameon=False, fontsize=8, loc="upper right")
    a.set_aspect("equal", adjustable="datalim")

    g = idx.groupby(["season", "label"]).size().unstack(fill_value=0).sort_index()
    x = np.arange(len(g))
    b.bar(x, g[0], width=0.6, color=BLUE, label="pas de stress", edgecolor="white", linewidth=1)
    b.bar(x, g[1], width=0.6, bottom=g[0], color=ORANGE, label="stress", edgecolor="white", linewidth=1)
    for i, (n0, n1) in enumerate(zip(g[0], g[1])):
        b.text(i, n0 + n1 + 3, f"{100 * n1 / (n0 + n1):.0f} %", ha="center", fontsize=8, color=INK)
    b.set_xticks(x, [s.replace("-20", "-") for s in g.index], fontsize=8)
    b.set_ylabel("échantillons")
    b.set_ylim(0, (g[0] + g[1]).max() * 1.22)
    top = (g[0] + g[1]).max() * 1.14
    for lo, hi, name in ((0, 3, "entraînement (475)"), (4, 4, "validation (111)"), (5, 5, "test (134)")):
        b.plot([lo - 0.3, hi + 0.3], [top, top], color=INK2, lw=1)
        b.text((lo + hi) / 2, top * 1.015, name, ha="center", fontsize=8, color=INK2)
    b.set_title("(b) Échantillons par saison (part de stress au-dessus)", fontsize=9.5, color=INK, loc="left")
    b.yaxis.grid(color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.tight_layout()
    fig.savefig(OUT / "donnees.png", dpi=170)
    plt.close(fig)


def exemples(cfg: dict) -> None:
    idx = pd.read_csv(cfg["paths"]["processed_index"])
    sdir = Path(cfg["paths"]["processed_samples"])
    t = idx[(idx.season == "2024-2025") & (idx.valid_frac > 0.95) & idx.date.str[5:7].isin(["11", "12"])]
    picks = [t[t.label == 0].sort_values("rain_window_mm").sample_id.iloc[-1],   # sain : le plus arrosé
             t[t.label == 1].sort_values("rain_window_mm").sample_id.iloc[0]]    # stress : le plus sec
    feats = cfg["meteo"]["parameters"]
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.2), gridspec_kw={"width_ratios": [1, 1, 2.2]})
    for row, sid in enumerate(picks):
        r = idx[idx.sample_id == sid].iloc[0]
        with np.load(sdir / f"{sid}.npz") as z:
            img, met = z["image"], z["meteo"]
        rgb = np.clip(img[[2, 1, 0]].transpose(1, 2, 0) / 0.25, 0, 1)
        ax[row, 0].imshow(rgb)
        ax[row, 1].imshow(img[-1], cmap="Greens", vmin=0, vmax=0.8)
        for k in (0, 1):
            ax[row, k].set_xticks([])
            ax[row, k].set_yticks([])
        lab = "STRESS" if r.label == 1 else "pas de stress"
        ax[row, 0].set_ylabel(f"{sid}\n{lab}", fontsize=8, color=INK)
        ax[row, 0].set_title("RGB" if row == 0 else "", fontsize=9, color=INK)
        ax[row, 1].set_title(f"NDVI moyen {r.ndvi_mean:.2f}", fontsize=8.5, color=INK)
        names = feats or ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M", "ALLSKY_SFC_SW_DWN", "WS2M",
                          "GWETTOP", "GWETROOT"]
        rain, soil = met[:, names.index("PRECTOTCORR")], met[:, names.index("GWETTOP")]
        d = np.arange(-len(rain), 0)
        c = ax[row, 2]
        c.bar(d, rain, color=BLUE, width=0.8)
        c.set_ylim(0, max(25, rain.max() * 1.1))
        c.set_ylabel("pluie (mm/j)")
        c.set_title(f"pluie sur 30 jours : {rain.sum():.0f} mm ; humidité du sol {soil.mean():.2f}\n"
                    f"NDMI {r.ndmi_mean:.2f} (seuil du mois {r.ndmi_threshold:.2f})",
                    fontsize=8.5, color=INK, loc="left")
        c.yaxis.grid(color=GRID, lw=0.6)
        c.set_axisbelow(True)
        if row == 1:
            c.set_xlabel("jour relatif à la date de l'image")
    fig.tight_layout()
    fig.savefig(OUT / "exemples.png", dpi=170)
    plt.close(fig)


def calibration(cfg: dict) -> dict:
    """Seuils d'alerte : statistiques de périodes « normales » (validation, test sans dérive) et scénario dérivé."""
    import json

    import onnxruntime as ort
    from scipy.stats import ks_2samp

    from src.monitoring.drift import mmd_stat, psi
    from src.serving.export import to_numpy_inputs
    from src.t5.common import batches
    pkg = Path(cfg["t6"]["package_dir"])
    conf = json.loads((pkg / "serving_config.json").read_text(encoding="utf-8"))
    with np.load(pkg / "reference.npz") as z:
        ref = {"emb": z["emb_image"], "chm": z["channel_means"], "met": z["meteo_means"], "prob": z["prob_val"]}
        thr = json.loads(str(z["thresholds"]))
    sess = ort.InferenceSession(str(pkg / "model.onnx"), providers=["CPUExecutionProvider"])
    T = conf["routes"]["fusion"]["temperature"]

    def feats(split):
        ds, bs = batches(cfg, split)
        emb, chm, prob = [], [], []
        for b in bs:
            o = dict(zip(["logit", "emb_image"], sess.run(["logit", "emb_image"], to_numpy_inputs(b, "fusion"))))
            emb.append(o["emb_image"])
            prob.append(1 / (1 + np.exp(-o["logit"] / T)))
            img = b["inputs"]["image"].numpy()
            v = img[:, -1:]
            chm.append((img[:, :-1] * v).sum((2, 3)) / np.maximum(v.sum((2, 3)), 1))
        met = []
        for i in range(len(ds)):
            with np.load(ds.dir / ds.items.iloc[i].sample_file) as z:
                met.append(z["meteo"].mean(0))
        return {"emb": np.concatenate(emb), "chm": np.concatenate(chm), "met": np.stack(met),
                "prob": np.concatenate(prob)}

    M = cfg["t6"]["monitoring"]
    rng, lum = np.random.default_rng(1), float(ref["chm"][:, :-1].mean())
    keys = ["mmd2_image", "luminosite_delta", "ks_meteo_max", "psi_predictions"]
    dist = {}
    for split in ("val", "test"):
        f, out = feats(split), {k: [] for k in keys}
        for _ in range(M["calibration_periods"]):
            i = rng.choice(len(f["emb"]), M["period_size"], replace=True)
            out["mmd2_image"].append(mmd_stat(ref["emb"], f["emb"][i], thr["mmd_sigma2"]))
            out["luminosite_delta"].append(float(f["chm"][i, :-1].mean()) - lum)
            out["ks_meteo_max"].append(max(ks_2samp(ref["met"][:, j], f["met"][i, j]).statistic
                                           for j in range(ref["met"].shape[1])))
            out["psi_predictions"].append(psi(ref["prob"], f["prob"][i]))
        dist[split] = {k: np.asarray(v) for k, v in out.items()}
    sc = pd.read_csv("reports/t6/scenario/periodes.csv")
    drifted = sc[sc.facteur_luminosite < 1]
    titles = {"mmd2_image": "Image : MMD² des embeddings", "luminosite_delta": "Image : écart de luminosité",
              "ks_meteo_max": "Météo : KS maximal", "psi_predictions": "Prédictions : PSI"}
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
    rates = {}
    for a, k in zip(ax, keys):
        v, t = dist["val"][k], dist["test"][k]
        lo = min(v.min(), t.min(), drifted[k].min())
        hi = max(v.max(), t.max(), drifted[k].max())
        bins = np.linspace(lo, hi, 40)
        a.hist(v, bins, color="#9c9c9c", alpha=0.9, label="validation (calibration)")
        a.hist(t, bins, color=BLUE, alpha=0.55, label="test, sans dérive")
        for x in drifted[k]:
            a.axvline(x, color=ORANGE, lw=1.2, ymax=0.18)
        if k == "luminosite_delta":
            for x in (thr["luminosite_bas"], thr["luminosite_haut"]):
                a.axvline(x, color=INK, ls="--", lw=1)
            rates[k] = (float(((v < thr["luminosite_bas"]) | (v > thr["luminosite_haut"])).mean()),
                        float(((t < thr["luminosite_bas"]) | (t > thr["luminosite_haut"])).mean()))
        else:
            a.axvline(thr[k], color=INK, ls="--", lw=1)
            rates[k] = (float((v > thr[k]).mean()), float((t > thr[k]).mean()))
        a.set_title(titles[k], fontsize=9, color=INK, loc="left")
        a.set_yticks([])
        a.spines["left"].set_visible(False)
    ax[0].legend(frameon=False, fontsize=7, loc="upper right")
    ax[1].text(0.02, 0.95, "traits orange :\npériodes assombries\ndu scénario", transform=ax[1].transAxes,
               fontsize=7, color=ORANGE, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=170)
    plt.close(fig)
    return rates


if __name__ == "__main__":
    cfg = yaml.safe_load(open("configs/params.yaml", encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    donnees(cfg)
    exemples(cfg)
    print("périodes au-delà du seuil (validation, test sans dérive) :", calibration(cfg))
    print(OUT)
