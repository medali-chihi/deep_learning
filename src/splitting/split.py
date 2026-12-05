"""Découpage train / val / test par SAISON AGRICOLE (pas de mélange temporel) + statistiques de normalisation.

- Chaque échantillon est affecté selon sa saison (config split.train / val / test). Aucun tirage
  aléatoire : le découpage est déterministe (la graine globale reste fixée pour les étapes suivantes).
- Contrôle anti-fuite : aucune date d'image ni aucun jour de fenêtre météo partagé entre deux ensembles.
- Normalisation : moyenne / écart-type par canal image et par variable météo, calculés sur le TRAIN
  seulement (pixels valides uniquement pour l'image), à appliquer au chargement (T4).

Entrées  : data/processed/index.csv + samples/
Sorties  : data/processed/splits/{train,val,test}.csv, data/processed/splits/norm_stats.json

Usage :
    python -m src.splitting.split --config configs/params.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import get_logger, load_config

log = get_logger("splitting.split")
SPLITS = ("train", "val", "test")


def assign_split(cfg: dict, df: pd.DataFrame) -> pd.Series:
    mapping = {s: name for name in SPLITS for s in cfg["split"][name]}
    return df["season"].map(mapping)


def check_no_leakage(df: pd.DataFrame) -> None:
    """Lève une erreur si deux ensembles partagent une date d'image ou un jour de fenêtre météo."""
    days = {}
    for name, g in df.groupby("split"):
        s = set()
        for r in g.itertuples():
            s.update(pd.date_range(r.meteo_start, r.date).strftime("%Y-%m-%d"))   # fenêtre + date image
        days[name] = s
    for a in SPLITS:
        for b in SPLITS:
            if a < b and a in days and b in days and days[a] & days[b]:
                raise RuntimeError(f"Fuite temporelle entre {a} et {b} : {len(days[a] & days[b])} jours communs")


def norm_stats(cfg: dict, train: pd.DataFrame) -> dict:
    sdir = Path(cfg["paths"]["processed_samples"])
    img_sum = img_sq = n_px = met = None
    mets = []
    for f in train["sample_file"]:
        with np.load(sdir / f) as z:
            x, v = z["image"].astype(np.float64), z["valid"]
            xs = x[:, v]                                        # [C, n_pixels_valides]
            img_sum = xs.sum(1) if img_sum is None else img_sum + xs.sum(1)
            img_sq = (xs ** 2).sum(1) if img_sq is None else img_sq + (xs ** 2).sum(1)
            n_px = v.sum() if n_px is None else n_px + v.sum()
            mets.append(z["meteo"])
            channels, met_feats = [str(c) for c in z["channels"]], [str(f) for f in z["meteo_features"]]
    mean = img_sum / n_px
    std = np.sqrt(img_sq / n_px - mean ** 2)
    met = np.concatenate(mets)                                   # [N*T, F]
    return {
        "computed_on": "train", "n_samples": int(len(train)),
        "image": {"channels": channels, "mean": mean.round(6).tolist(), "std": std.round(6).tolist()},
        "meteo": {"features": met_feats, "mean": met.mean(0).round(6).tolist(), "std": met.std(0).round(6).tolist()},
    }


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    df = pd.read_csv(cfg["paths"]["processed_index"])
    df["split"] = assign_split(cfg, df)
    n_out = int(df["split"].isna().sum())
    if n_out:
        log.warning("%d échantillons hors des saisons déclarées -> ignorés", n_out)
    df = df.dropna(subset=["split"])
    check_no_leakage(df)
    log.info("Contrôle anti-fuite OK (aucun jour partagé entre ensembles)")

    out = Path(cfg["paths"]["splits_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        g = df[df["split"] == name]
        g.to_csv(out / f"{name}.csv", index=False)
        log.info("%-5s : %4d échantillons, %5.1f %% stress, saisons %s",
                 name, len(g), 100 * g["label"].mean() if len(g) else float("nan"), sorted(g["season"].unique()))
    stats = norm_stats(cfg, df[df["split"] == "train"])
    (out / "norm_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info("Statistiques de normalisation (train) écrites dans %s", out / "norm_stats.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
