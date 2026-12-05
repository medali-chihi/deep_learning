"""Contrôles qualité des données, par zone. Le processus s'arrête (code 1) si un contrôle CRITIQUE échoue.

  --stage raw        : schéma météo (colonnes, période, NaN, doublons, bornes physiques),
                       patchs Sentinel-2 (dimensions, types, bandes, taux de rejet).
  --stage processed  : cohérence inter-modalités (chaque échantillon a image + météo + label),
                       fenêtre météo strictement avant l'image, label binaire, pas de NaN,
                       pas de fuite entre train / val / test.

Les seuils sont dans configs/params.yaml (section validation).

Usage :
    python -m src.validation.checks --config configs/params.yaml --stage raw
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import get_logger, load_config, load_sites, meteo_period

log = get_logger("validation.checks")


class Report:
    def __init__(self):
        self.results = []

    def check(self, name: str, ok: bool, detail: str = "", critical: bool = True):
        self.results.append({"check": name, "ok": bool(ok), "critical": critical, "detail": detail})
        level = log.info if ok else (log.error if critical else log.warning)
        level("[%s] %s %s", "OK" if ok else ("ÉCHEC" if critical else "ALERTE"), name, detail)

    @property
    def failed(self):
        return [r for r in self.results if r["critical"] and not r["ok"]]


def check_raw(cfg: dict, rep: Report) -> None:
    v = cfg["validation"]
    params = cfg["meteo"]["parameters"]
    start, end = meteo_period(cfg)
    n_days = len(pd.date_range(start, end))
    sites = load_sites(cfg)
    rep.check("sites: au moins 2 sites", len(sites) >= 2, f"n={len(sites)}")
    for s in sites:
        f = Path(cfg["paths"]["raw_meteo"]) / f"meteo_{s['id']}_{start}_{end}.csv"
        if not f.exists():
            rep.check(f"meteo {s['id']}: fichier présent", False, str(f))
            continue
        df = pd.read_csv(f, parse_dates=["date"])
        miss = sorted(set(["date", "site_id"] + params) - set(df.columns))
        rep.check(f"meteo {s['id']}: colonnes", not miss, f"manquantes={miss}" if miss else "")
        if miss:
            continue
        rep.check(f"meteo {s['id']}: 1 ligne/jour", len(df) == n_days and df["date"].is_unique,
                  f"{len(df)} lignes, attendu {n_days}")
        nan_rate = float(df[params].isna().mean().max())
        rep.check(f"meteo {s['id']}: NaN", nan_rate <= v["max_missing_rate"], f"max={nan_rate:.3%}")
        out = []
        for var, (lo, hi) in v["meteo_bounds"].items():
            bad = int(((df[var] < lo) | (df[var] > hi)).sum())
            if bad:
                out.append(f"{var}:{bad}")
        rep.check(f"meteo {s['id']}: bornes physiques", not out, ",".join(out))

    idx_path = Path(cfg["paths"]["raw_sentinel2"]) / "index.csv"
    idx = pd.read_csv(idx_path)
    idx = idx[idx["site_id"].isin([s["id"] for s in sites])]
    rep.check("s2: pas de doublon (site, date)", not idx.duplicated(["site_id", "date"]).any())
    kept = idx[idx["status"] == "kept"]
    rej = 1 - len(kept) / max(len(idx), 1)
    rep.check("s2: taux de rejet", rej <= v["max_s2_reject_rate"], f"{rej:.1%}", critical=False)
    per_site = kept.groupby("site_id").size().reindex([s["id"] for s in sites], fill_value=0)
    rep.check("s2: patchs par site", per_site.min() >= v["min_patches_per_site"],
              f"min={per_site.min()} ({per_site.idxmin()})")
    size, nb = cfg["sentinel2"]["patch_size_px"], len(cfg["sentinel2"]["bands"])
    bad = []
    for r in kept.itertuples():
        with np.load(Path(cfg["paths"]["raw_sentinel2"]) / r.file) as z:
            if z["bands"].shape != (nb, size, size) or z["bands"].dtype != np.uint16 \
                    or z["scl"].shape != (size, size) or list(z["band_names"]) != cfg["sentinel2"]["bands"]:
                bad.append(r.file)
    rep.check("s2: dimensions / types / bandes des patchs", not bad, f"{len(bad)} invalides {bad[:3]}")


def check_processed(cfg: dict, rep: Report) -> None:
    P = cfg["paths"]
    idx = pd.read_csv(P["processed_index"], parse_dates=["date", "meteo_start", "meteo_end"])
    lp = json.loads((Path(P["processed_index"]).parent / "label_params.json").read_text(encoding="utf-8"))
    days = cfg["alignment"]["window_days"]
    rep.check("processed: échantillons", len(idx) > 0, f"n={len(idx)}")
    rep.check("processed: clé (site, date) unique", not idx.duplicated(["site_id", "date"]).any())
    known = {s["id"] for s in load_sites(cfg)}
    rep.check("processed: site_id connus", idx["site_id"].isin(known).all())
    rep.check("processed: fenêtre météo strictement avant l'image",
              bool((idx["meteo_end"] == idx["date"] - pd.Timedelta(days=1)).all()
                   and (idx["meteo_start"] == idx["date"] - pd.Timedelta(days=days)).all()))
    rep.check("processed: label binaire", set(idx["label"].unique()) <= {0, 1})
    n_ch = len(lp["image_channels"])
    excl = set(cfg["alignment"]["image_bands_exclude"]) & set(lp["image_channels"])
    rep.check("processed: bandes du label absentes de l'entrée image", not excl, f"présentes={sorted(excl)}")
    bad = []
    for r in idx.itertuples():
        f = Path(P["processed_samples"]) / r.sample_file
        if not f.exists():
            bad.append(f"{r.sample_file}: absent")
            continue
        with np.load(f) as z:
            img, met, y = z["image"], z["meteo"], int(z["label"])
            size = cfg["sentinel2"]["patch_size_px"]
            if img.shape != (n_ch, size, size) or not np.isfinite(img).all():
                bad.append(f"{r.sample_file}: image {img.shape}")
            if met.shape != (days, len(lp["meteo_features"])) or not np.isfinite(met).all():
                bad.append(f"{r.sample_file}: meteo {met.shape}")
            if y != r.label:
                bad.append(f"{r.sample_file}: label incohérent avec l'index")
    rep.check("processed: chaque échantillon a image + météo + label valides", not bad,
              f"{len(bad)} problèmes {bad[:3]}")

    sdir = Path(P["splits_dir"])
    splits = {s: pd.read_csv(sdir / f"{s}.csv", parse_dates=["date", "meteo_start"]) for s in ("train", "val", "test")}
    for s, g in splits.items():
        rep.check(f"split {s}: non vide", len(g) > 0, f"n={len(g)}")
        seasons = set(g["season"])
        rep.check(f"split {s}: saisons attendues", seasons <= set(cfg["split"][s]), str(sorted(seasons)))
    ids = [set(g["sample_id"]) for g in splits.values()]
    rep.check("split: ensembles disjoints", not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]))
    rng = {s: (g["meteo_start"].min(), g["date"].max()) for s, g in splits.items() if len(g)}
    order = sorted(rng.items(), key=lambda kv: kv[1][0])
    overlap = [f"{a}/{b}" for (a, ra), (b, rb) in zip(order, order[1:]) if rb[0] <= ra[1]]
    rep.check("split: pas de chevauchement temporel (fenêtres comprises)", not overlap, ",".join(overlap))
    for s, g in splits.items():
        if len(g):
            p = g["label"].mean()
            rep.check(f"split {s}: les deux classes présentes", 0 < p < 1, f"{p:.1%} stress", critical=False)


def main(config_path: str, stage: str) -> None:
    cfg = load_config(config_path)
    rep = Report()
    {"raw": check_raw, "processed": check_processed}[stage](cfg, rep)
    out = Path(cfg["paths"]["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(rep.results, indent=2, ensure_ascii=False)
    (out / f"validation_{stage}.json").write_text(report_json, encoding="utf-8")
    n_ok = sum(r["ok"] for r in rep.results)
    log.info("Validation %s : %d/%d contrôles OK, %d échec(s) critique(s)",
             stage, n_ok, len(rep.results), len(rep.failed))
    if rep.failed:
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--stage", choices=["raw", "processed"], required=True)
    a = parser.parse_args()
    main(a.config, a.stage)
