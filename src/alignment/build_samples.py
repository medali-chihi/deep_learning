"""Alignement image ↔ météo/sol et construction du label.

Pour chaque patch prétraité (site s, date t) :
  - fenêtre météo/sol des `window_days` jours STRICTEMENT avant t : [t - window_days, t - 1] ;
  - échantillon rejeté (et compté) si la fenêtre est incomplète ou contient des NaN ;
  - label : stress = 1 si NDMI moyen du patch < seuil_NDMI ET pluie cumulée sur la fenêtre < seuil_pluie.
    Seuil NDMI, toujours estimé sur les seules saisons de TRAIN :
      'monthly_percentile' (défaut) : percentile du MOIS de l'image -> anomalie par rapport à la normale
          du mois (le NDMI suit d'abord la phénologie : bas en nov-déc, haut en mars-avril) ;
      'percentile' : percentile global ; 'fixed' : valeur fixe.
  - entrée image : bandes de réflectance SANS celles qui servent au label (anti-fuite) + canaux dérivés.

Entrées  : data/interim/sentinel2/ (index.csv + .npz), data/interim/meteo.csv
Sorties  : data/processed/samples/<site>_<date>.npz  (image float32 [C,64,64], meteo float32 [T,F], label)
           data/processed/index.csv
           data/processed/label_params.json  (seuils effectivement utilisés)

Usage :
    python -m src.alignment.build_samples --config configs/params.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import get_logger, load_config, season_of

log = get_logger("alignment.build_samples")


def meteo_window(met_site: pd.DataFrame, date: pd.Timestamp, days: int) -> pd.DataFrame:
    """Lignes météo de [date - days, date - 1] (la date de l'image est exclue)."""
    start, end = date - pd.Timedelta(days=days), date - pd.Timedelta(days=1)
    return met_site.loc[start:end]


def image_channels(cfg: dict, refl: np.ndarray, extras: dict, band_names) -> tuple:
    """Entrée image du modèle : réflectances SANS les bandes du label (anti-fuite) + canaux dérivés (NDVI).
    Utilisée par le pipeline ET par l'API d'inférence. Renvoie (image float32 [C, H, W], noms des canaux)."""
    al = cfg["alignment"]
    excluded = set(al["image_bands_exclude"])
    names = [str(n) for n in band_names]
    keep = [k for k, n in enumerate(names) if n not in excluded]
    img = [refl[keep]] + [np.nan_to_num(extras[c])[None] for c in al["image_extra_channels"]]
    channels = [names[k] for k in keep] + list(al["image_extra_channels"])
    return np.concatenate(img).astype(np.float32), channels


def ndmi_threshold(cfg: dict, df: pd.DataFrame):
    """Seuil NDMI par échantillon (Series alignée sur df) + description JSON des seuils utilisés."""
    lab = cfg["alignment"]["label"]
    mode = lab["ndmi_threshold_mode"]
    if mode == "fixed":
        v = float(lab["ndmi_threshold_fixed"])
        return pd.Series(v, index=df.index), v
    train = df[df["season"].isin(cfg["split"]["train"])]
    if train.empty:
        raise ValueError("Aucun échantillon dans les saisons de train : impossible de calculer le percentile NDMI")
    q = lab["ndmi_percentile"] / 100
    if mode == "percentile":
        v = float(train["ndmi_mean"].quantile(q))
        return pd.Series(v, index=df.index), v
    if mode == "monthly_percentile":
        month = pd.to_datetime(df["date"]).dt.month
        by_month = train["ndmi_mean"].groupby(pd.to_datetime(train["date"]).dt.month).quantile(q)
        missing = sorted(set(month) - set(by_month.index))
        if missing:                                    # ex. petit échantillon de CI : repli sur le percentile global
            log.warning("Mois sans échantillon de train %s : seuil NDMI global du train utilisé", missing)
            for m in missing:
                by_month.loc[m] = train["ndmi_mean"].quantile(q)
        return month.map(by_month), {int(m): round(float(v), 4) for m, v in by_month.sort_index().items()}
    raise ValueError(f"ndmi_threshold_mode inconnu : {mode}")


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    al, lab = cfg["alignment"], cfg["alignment"]["label"]
    params = cfg["meteo"]["parameters"]
    days = al["window_days"]
    s2_dir = Path(cfg["paths"]["interim_sentinel2"])
    out_dir = Path(cfg["paths"]["processed_samples"])
    out_dir.mkdir(parents=True, exist_ok=True)

    patches = pd.read_csv(s2_dir / "index.csv", parse_dates=["date"])
    met = pd.read_csv(cfg["paths"]["interim_meteo"], parse_dates=["date"])
    met_by_site = {s: g.set_index("date").sort_index() for s, g in met.groupby("site_id")}
    log.info("%d patchs prétraités, météo de %d sites", len(patches), len(met_by_site))

    # 1) appariement + caractéristiques nécessaires au label
    rows, rejected = [], {"no_meteo_site": 0, "incomplete_window": 0, "nan_in_window": 0, "nan_ndmi": 0}
    windows = {}
    for r in patches.itertuples():
        if r.site_id not in met_by_site:
            rejected["no_meteo_site"] += 1
            continue
        w = meteo_window(met_by_site[r.site_id], r.date, days)
        if len(w) != days:
            rejected["incomplete_window"] += 1
            continue
        if w[params].isna().any().any():
            rejected["nan_in_window"] += 1
            continue
        if np.isnan(r.ndmi_mean):
            rejected["nan_ndmi"] += 1
            continue
        sid = f"{r.site_id}_{r.date:%Y-%m-%d}"
        windows[sid] = w[params].to_numpy(np.float32)
        rows.append({
            "sample_id": sid, "site_id": r.site_id, "date": r.date.strftime("%Y-%m-%d"),
            "season": season_of(r.date, cfg["split"]["season_start_month"]),
            "meteo_start": w.index.min().strftime("%Y-%m-%d"), "meteo_end": w.index.max().strftime("%Y-%m-%d"),
            "interim_file": r.file, "ndvi_mean": r.ndvi_mean, "ndmi_mean": r.ndmi_mean,
            "valid_frac": r.valid_frac, "rain_window_mm": float(w[lab["rain_var"]].sum()),
        })
    df = pd.DataFrame(rows)
    log.info("Appariement : %d échantillons, rejets = %s", len(df), rejected)

    # 2) label (seuil NDMI estimé sur le train seulement)
    thr, thr_desc = ndmi_threshold(cfg, df)
    df["ndmi_threshold"] = thr.round(4)
    df["label"] = ((df["ndmi_mean"] < thr) & (df["rain_window_mm"] < lab["rain_threshold_mm"])).astype(int)
    log.info("Seuil NDMI (%s, p%s) = %s ; seuil pluie = %s mm -> %.1f %% de stress",
             lab["ndmi_threshold_mode"], lab.get("ndmi_percentile"), thr_desc, lab["rain_threshold_mm"],
             100 * df["label"].mean())

    # 3) tenseurs d'entrée (bandes du label exclues)
    channels = None
    for i, r in df.iterrows():
        with np.load(s2_dir / r.interim_file) as z:
            image, channels = image_channels(cfg, z["refl"], {c: z[c] for c in al["image_extra_channels"]},
                                             z["band_names"])
            valid = z["valid"]
        path = out_dir / f"{r.sample_id}.npz"
        np.savez_compressed(path, image=image, valid=valid, meteo=windows[r.sample_id],
                            label=np.int64(r.label), channels=np.array(channels),
                            meteo_features=np.array(params))
        df.at[i, "sample_file"] = path.name

    idx_path = Path(cfg["paths"]["processed_index"])
    df.to_csv(idx_path, index=False)
    label_params = {
        "ndmi_threshold": thr_desc, "ndmi_threshold_mode": lab["ndmi_threshold_mode"],
        "ndmi_percentile": lab.get("ndmi_percentile"), "ndmi_computed_on_seasons": cfg["split"]["train"],
        "rain_var": lab["rain_var"], "rain_threshold_mm": lab["rain_threshold_mm"], "window_days": days,
        "image_channels": channels, "image_bands_excluded": sorted(al["image_bands_exclude"]), "meteo_features": params,
        "n_samples": int(len(df)), "alignment_rejects": rejected,
    }
    (idx_path.parent / "label_params.json").write_text(json.dumps(label_params, indent=2), encoding="utf-8")
    log.info("Entrée image : %d canaux %s ; météo : [%d, %d]", len(channels), channels, days, len(params))
    log.info("Index : %s", idx_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
