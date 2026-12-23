"""Prétraitement Sentinel-2 : DN -> réflectance, NDVI, NDMI, masque de pixels valides.

Entrées  : data/raw/sentinel2/index.csv (patchs 'kept') + .npz bruts.
Sorties  : data/interim/sentinel2/<site>/<site>_<date>.npz
             refl  float32 [10, 64, 64]  réflectance de surface (DN * scale + offset, bornée)
             ndvi  float32 [64, 64]      (nir - red) / (nir + red)
             ndmi  float32 [64, 64]      (nir08 - swir16) / (nir08 + swir16)
             valid bool    [64, 64]      pixel ni nuage ni no-data (couche SCL)
           data/interim/sentinel2/index.csv (moyennes NDVI/NDMI sur les pixels valides).

La normalisation (moyenne / écart-type par canal) n'est PAS faite ici : elle est calculée sur
le seul ensemble d'entraînement à l'étape de découpage (src/splitting), pour éviter toute fuite.

Usage :
    python -m src.preprocessing.sentinel2 --config configs/params.yaml
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import get_logger, load_config

log = get_logger("preprocessing.sentinel2")


def patch_status(cfg: dict, scl: np.ndarray):
    """Fractions nuage / no-data (SCL) et décision de rejet, selon les seuils de la config.
    Appliquée à l'ingestion ET par l'API d'inférence (un patch rejeté n'est pas donné au modèle)."""
    s2 = cfg["sentinel2"]
    nodata = float(np.isin(scl, s2["scl_nodata_classes"]).mean())
    cloud = float(np.isin(scl, s2["scl_cloud_classes"]).mean())
    if nodata > s2["max_patch_nodata_frac"]:
        status = "rejected_nodata"
    elif cloud > s2["max_patch_cloud_frac"]:
        status = "rejected_cloud"
    else:
        status = "kept"
    return cloud, nodata, status


def normalized_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    den = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den > 0, (a - b) / den, np.nan)
    return out.astype(np.float32)


def process_patch(cfg: dict, raw_path: Path) -> dict:
    with np.load(raw_path) as z:
        bands, scl, names = z["bands"], z["scl"], list(z["band_names"])
    return process_arrays(cfg, bands, scl, names)


def process_arrays(cfg: dict, bands: np.ndarray, scl: np.ndarray, names: list) -> dict:
    """DN [B, H, W] + couche SCL -> réflectance bornée, NDVI, NDMI, masque valide.
    Utilisée par le pipeline (process_patch) ET par l'API d'inférence (src/serving/features.py)."""
    s2 = cfg["sentinel2"]
    lo, hi = cfg["preprocessing"]["clip_reflectance"]
    names = [str(n) for n in names]
    refl = bands.astype(np.float32) * s2["reflectance"]["scale"] + s2["reflectance"]["offset"]
    n_clipped = int(((refl < lo) | (refl > hi)).sum())
    refl = np.clip(refl, lo, hi)
    b = {n: refl[i] for i, n in enumerate(names)}
    ndvi = normalized_diff(b["nir"], b["red"])
    ndmi = normalized_diff(b["nir08"], b["swir16"])
    valid = ~np.isin(scl, s2["scl_cloud_classes"] + s2["scl_nodata_classes"])
    return dict(refl=refl, ndvi=ndvi, ndmi=ndmi, valid=valid, band_names=np.array(names),
                n_clipped=n_clipped)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_sentinel2"])
    out_dir = Path(cfg["paths"]["interim_sentinel2"])
    raw_idx = pd.read_csv(raw_dir / "index.csv")
    kept = raw_idx[raw_idx["status"] == "kept"]
    log.info("Index brut : %d lignes, %d patchs gardés", len(raw_idx), len(kept))

    rows = []
    for r in kept.itertuples():
        p = process_patch(cfg, raw_dir / r.file)
        out = out_dir / r.file
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, refl=p["refl"], ndvi=p["ndvi"], ndmi=p["ndmi"], valid=p["valid"],
                            band_names=p["band_names"])
        v = p["valid"]
        rows.append({
            "site_id": r.site_id, "date": r.date, "item_id": r.item_id, "file": r.file,
            "valid_frac": round(float(v.mean()), 4),
            "ndvi_mean": float(np.nanmean(p["ndvi"][v])) if v.any() else np.nan,
            "ndmi_mean": float(np.nanmean(p["ndmi"][v])) if v.any() else np.nan,
            "n_clipped_px": p["n_clipped"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "index.csv", index=False)
    log.info("%d patchs écrits dans %s", len(df), out_dir)
    log.info("NDVI moyen : %.3f ± %.3f | NDMI moyen : %.3f ± %.3f | pixels bornés : %d",
             df.ndvi_mean.mean(), df.ndvi_mean.std(), df.ndmi_mean.mean(), df.ndmi_mean.std(),
             df.n_clipped_px.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
