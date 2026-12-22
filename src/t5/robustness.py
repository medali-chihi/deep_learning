"""T5, partie D : robustesse des modèles finaux (5 variantes × 5 graines).

1. Modalités manquantes à l'inférence : 0 / 25 / 50 / 100 % des échantillons sans image (ou sans météo).
2. Corruptions d'intensité croissante (entrées normalisées) :
   image : bruit gaussien, flou gaussien, occlusion (carré « nuage » : pixels mis à 0 et masque des pixels
   clairs à 0, comme un vrai nuage après prétraitement) ;
   météo : bruit gaussien, valeurs aberrantes (±5 é.-t.), troncature (derniers jours indisponibles).
3. Incohérence : la météo d'un autre échantillon du test est associée à chaque image. Quelle modalité le modèle
   suit-il ? (part des prédictions égales au label du « donneur » météo quand les deux labels diffèrent).
4. Décalage de distribution : synthèse des plis par saison (t5_cv) et du décalage géographique (t5_shift).

Le score de robustesse sur la VALIDATION (moyenne des conditions de niveau moyen) sert à la sélection du modèle
final ; les courbes du TEST sont rapportées.

Usage :
    python -m src.t5.robustness --config configs/params.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.common import get_logger, load_config
from src.t5.common import VARIANTS, auprc, batches, final_path, load_model, out_dir, run_model, write_json

log = get_logger("t5.robustness")
NAMES = {"image_only": "Image seule", "meteo_only": "Météo seule", "late": "Fusion tardive",
         "concat": "Concaténation", "gmu": "GMU"}


# ----------------------------------------------------------------------------- perturbations (sur un batch)
def _copy(b: dict) -> dict:
    return {**b, "inputs": {k: (None if v is None else v.clone()) for k, v in b["inputs"].items()},
            "mask": {k: v.clone() for k, v in b["mask"].items()},
            **({"lengths": b["lengths"].clone()} if "lengths" in b else {})}


def missing(mod: str, rate: float, rng: np.random.Generator):
    def f(b):
        b = _copy(b)
        drop = torch.from_numpy(rng.random(len(b["y"])) < rate)
        b["mask"][mod] = b["mask"][mod] * (~drop).float()
        return b
    return f


def gaussian_kernel(sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def image_corruption(kind: str, level: float, rng: np.random.Generator):
    def f(b):
        b = _copy(b)
        x = b["inputs"].get("image")
        if x is None or level == 0:
            return b
        bands = x[:, :-1]
        if kind == "gaussian_noise":
            bands += level * torch.from_numpy(rng.standard_normal(bands.shape).astype(np.float32))
        elif kind == "blur":
            k = gaussian_kernel(level)
            c, r = bands.shape[1], len(k) // 2
            kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
            ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
            y = F.conv2d(F.pad(bands, (r, r, 0, 0), mode="replicate"), kx, groups=c)
            x[:, :-1] = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), ky, groups=c)
        elif kind == "occlusion":
            H = x.shape[-1]
            side = int(round(H * np.sqrt(level)))
            for i in range(x.shape[0]):
                r0, c0 = rng.integers(0, H - side + 1, size=2)
                x[i, :, r0:r0 + side, c0:c0 + side] = 0.0      # bandes = moyenne du train, masque clair = 0
        return b
    return f


def meteo_corruption(kind: str, level: float, rng: np.random.Generator):
    def f(b):
        b = _copy(b)
        x = b["inputs"].get("meteo")
        if x is None or level == 0:
            return b
        if kind == "gaussian_noise":
            x += level * torch.from_numpy(rng.standard_normal(x.shape).astype(np.float32))
        elif kind == "outliers":
            sel = torch.from_numpy(rng.random(x.shape) < level)
            sign = torch.from_numpy(rng.choice([-1.0, 1.0], size=x.shape).astype(np.float32))
            x[sel] = 5.0 * sign[sel]
        elif kind == "truncation":
            k = int(level)
            x[:, x.shape[1] - k:] = 0.0
            b["lengths"] = torch.clamp(b["lengths"] - k, min=1)
        return b
    return f


def mismatch(perm: np.ndarray):
    """Remplace la météo de l'échantillon i par celle de perm[i] (batch unique contenant tout le jeu)."""
    def f(b):
        b = _copy(b)
        if b["inputs"].get("meteo") is not None:
            b["inputs"]["meteo"] = b["inputs"]["meteo"][perm]
            b["lengths"] = b["lengths"][perm]
        return b
    return f


# ----------------------------------------------------------------------------- évaluation
def conditions(R: dict) -> list:
    out = [("manquante_image", r, "missing", "image") for r in R["missing_rates"]]
    out += [("manquante_meteo", r, "missing", "meteo") for r in R["missing_rates"]]
    out += [(f"image_{k}", lv, "image", k) for k, lvs in R["image"].items() for lv in lvs]
    out += [(f"meteo_{k}", lv, "meteo", k) for k, lvs in R["meteo"].items() for lv in lvs]
    return out


def make_transform(kind, arg, level, rng):
    return {"missing": lambda: missing(arg, level, rng), "image": lambda: image_corruption(arg, level, rng),
            "meteo": lambda: meteo_corruption(arg, level, rng)}[kind]()


def evaluate_split(cfg: dict, split: str, repeats: int) -> pd.DataFrame:
    R = cfg["t5"]["robustness"]
    rows = []
    for v in VARIANTS:
        mods = cfg["model"]["variants"][v]["modalities"]
        ds, bs = batches(cfg, split, mods, batch_size=1024)          # un seul batch : toutes les perturbations
        y = ds.items.label.to_numpy()
        for s in cfg["t5"]["seeds"]:
            model, _ = load_model(final_path(cfg, v, s))
            for cond, level, kind, arg in conditions(R):
                random_needed = (kind == "missing" and 0 < level < 1) or (
                    level > 0 and arg in ("gaussian_noise", "occlusion", "outliers"))
                reps = repeats if random_needed else 1
                vals = []
                for r in range(reps):
                    rng = np.random.default_rng(1000 * s + r)
                    vals.append(auprc(y, run_model(model, bs, make_transform(kind, arg, level, rng))["p"]))
                rows.append({"split": split, "variant": v, "seed": s, "condition": cond, "level": level,
                             "auprc": float(np.mean(vals))})
        log.info("%s / %s : %d conditions", split, v, len(conditions(R)))
    return pd.DataFrame(rows)


def evaluate_mismatch(cfg: dict, repeats: int = 10) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        mods = cfg["model"]["variants"][v]["modalities"]
        ds, bs = batches(cfg, "test", mods, batch_size=1024)
        y = ds.items.label.to_numpy()
        for s in cfg["t5"]["seeds"]:
            model, ck = load_model(final_path(cfg, v, s))
            base = run_model(model, bs)
            for r in range(repeats):
                rng = np.random.default_rng(s * 100 + r)
                perm = rng.permutation(len(y))
                while (perm == np.arange(len(y))).any():                # dérangement : jamais sa propre météo
                    perm = rng.permutation(len(y))
                o = run_model(model, bs, mismatch(perm))
                yhat = (o["p"] >= ck["threshold"]).astype(int)
                y_donor = y[perm]
                diff = y != y_donor
                ent = lambda p: float(np.mean(-(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))))  # noqa: E731
                rows.append({"variant": v, "seed": s, "rep": r,
                             "auprc_label_image": auprc(y, o["p"]), "auprc_label_meteo": auprc(y_donor, o["p"]),
                             "suit_meteo_%": 100 * float((yhat[diff] == y_donor[diff]).mean()) if diff.any() else np.nan,
                             "suit_image_%": 100 * float((yhat[diff] == y[diff]).mean()) if diff.any() else np.nan,
                             "entropie_coherent": ent(base["p"]), "entropie_incoherent": ent(o["p"]),
                             "porte_coherent": float(base["gate"].mean()) if base["gate"] is not None else np.nan,
                             "porte_incoherent": float(o["gate"].mean()) if o["gate"] is not None else np.nan})
    return pd.DataFrame(rows)


def shift_summary(cfg: dict) -> dict:
    out = {}
    d = Path(cfg["t5"]["out_dir"])
    files = sorted((d / "shift").glob("de_*.json"))
    if files:
        df = pd.DataFrame([r for f in files for r in json.loads(f.read_text())])
        g = df.groupby(["fold", "variant"])
        geo = pd.DataFrame({c: g[c].mean().map("{:.3f}".format) + " ± " + g[c].std().fillna(0).map("{:.3f}".format)
                            for c in ("source_auprc", "cible_auprc")})
        geo["prévalence source / cible"] = (g.source_prevalence.first().map("{:.3f}".format) + " / "
                                            + g.cible_prevalence.first().map("{:.3f}".format))
        out["geographique"] = geo
    files = sorted((d / "cv").glob("*.json"))
    if files:
        cv = pd.DataFrame([r for f in files for r in json.loads(f.read_text())])
        out["temporel"] = cv.pivot_table(index="fold", columns="variant", values="fold_auprc", aggfunc="mean").round(3)
        out["prevalence"] = cv.groupby("fold").fold_prevalence.first().round(3)
    return out


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    R = cfg["t5"]["robustness"]
    out = out_dir(cfg, "robustness")
    torch.set_num_threads(cfg["train"].get("num_threads", 4))
    test = evaluate_split(cfg, "test", R["repeats"])
    val = evaluate_split(cfg, "val", max(1, R["repeats"] // 2))
    curves = pd.concat([test, val], ignore_index=True)
    curves.to_csv(out / "curves.csv", index=False)
    mm = evaluate_mismatch(cfg)
    mm.to_csv(out / "mismatch.csv", index=False)

    # score de robustesse : moyenne des conditions « intensité moyenne » (indice 2) + 50 % de modalité manquante
    def score(df):
        sel = []
        for c, g in df.groupby("condition"):
            lv = sorted(g.level.unique())
            sel.append(g[g.level == (0.5 if c.startswith("manquante") else lv[min(2, len(lv) - 1)])])
        d = pd.concat(sel)
        return d.groupby("variant").auprc.mean().to_dict(), d.groupby(["variant", "condition"]).auprc.mean()
    sc_val, _ = score(val)
    sc_test, detail = score(test)
    clean = test[(test.level == 0) & (test.condition == "manquante_image")].groupby("variant").auprc.mean()
    summary = {"score_val": sc_val, "score_test": sc_test, "clean_test": clean.to_dict(),
               "mismatch": mm.drop(columns=["seed", "rep"]).groupby("variant").mean().round(4).to_dict("index")}
    write_json(out / "summary.json", summary)
    _plots(test, mm, out, R)
    _write_md(cfg, test, mm, summary, detail, shift_summary(cfg), out)
    log.info("Robustesse : %s", out / "robustness.md")


def _plots(test: pd.DataFrame, mm: pd.DataFrame, out: Path, R: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [("Modalité manquante à l'inférence", ["manquante_image", "manquante_meteo"], "part des échantillons"),
              ("Corruptions de l'image", [f"image_{k}" for k in R["image"]], "intensité"),
              ("Corruptions de la météo", [f"meteo_{k}" for k in R["meteo"]], "intensité")]
    labels = {"manquante_image": "image absente", "manquante_meteo": "météo absente",
              "image_gaussian_noise": "bruit gaussien (é.-t.)", "image_blur": "flou (sigma, px)",
              "image_occlusion": "occlusion / nuage (part)", "meteo_gaussian_noise": "bruit gaussien (é.-t.)",
              "meteo_outliers": "valeurs aberrantes (part)", "meteo_truncation": "derniers jours manquants"}
    for i, (title, conds, xl) in enumerate(groups):
        fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.4), squeeze=False, sharey=True)
        for ax, c in zip(axes[0], conds):
            for v in VARIANTS:
                g = test[(test.condition == c) & (test.variant == v)].groupby("level").auprc
                m, s = g.mean(), g.std()
                ax.errorbar(m.index, m.values, yerr=s.values, marker="o", ms=3, capsize=2, label=NAMES[v])
            ax.set(title=labels[c], xlabel=xl)
        axes[0][0].set_ylabel("AUC-PR (test)")
        axes[0][-1].legend(fontsize=7)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(out / f"robustness_{i}.png", dpi=130)
        plt.close(fig)
    g = mm.groupby("variant")[["suit_image_%", "suit_meteo_%"]].mean().reindex(VARIANTS)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = np.arange(len(VARIANTS))
    ax.bar(x - 0.2, g["suit_image_%"], 0.4, label="suit le label de l'image")
    ax.bar(x + 0.2, g["suit_meteo_%"], 0.4, label="suit le label de la météo")
    ax.set_xticks(x, [NAMES[v] for v in VARIANTS])
    ax.set(ylabel="% des cas où les labels diffèrent", title="Image et météo de deux échantillons différents")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "mismatch.png", dpi=130)
    plt.close(fig)


def _write_md(cfg, test, mm, summary, detail, shift, out: Path) -> None:
    L = ["# T5 — Robustesse (test 2024-25, moyenne sur 5 graines)\n", "## Modalité manquante et corruptions\n"]
    piv = test.groupby(["condition", "level", "variant"]).auprc.mean().unstack("variant")[VARIANTS].round(3)
    L += [piv.to_markdown(), "\n## Score de robustesse (conditions d'intensité moyenne + 50 % de modalité absente)\n",
          "| Modèle | Test propre | Score robustesse test | Score robustesse validation |", "|---|---|---|---|"]
    for v in VARIANTS:
        L.append(f"| {NAMES[v]} | {summary['clean_test'][v]:.3f} | {summary['score_test'][v]:.3f} | "
                 f"{summary['score_val'][v]:.3f} |")
    g = mm.drop(columns=["seed", "rep"]).groupby("variant").mean().reindex(VARIANTS).round(3)
    L += ["\n## Incohérence entre modalités (météo d'un autre échantillon)\n", g.to_markdown(),
          "\n`suit_meteo_%` / `suit_image_%` : parmi les paires dont les deux labels diffèrent, part des prédictions "
          "égales au label de la météo / de l'image. Entropie : incertitude moyenne des prédictions."]
    if "temporel" in shift:
        L += ["\n## Décalage temporel : validation croisée par saison (AUC-PR sur la saison retenue)\n",
              pd.concat([shift["temporel"], shift["prevalence"].rename("prévalence")], axis=1).to_markdown()]
    if "geographique" in shift:
        L += ["\n## Décalage géographique : entraîné sur une région, testé sur le test des deux régions\n",
              shift["geographique"].to_markdown()]
    (out / "robustness.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    main(ap.parse_args().config)
