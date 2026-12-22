"""Prétraitement météo/sol : regroupe les CSV NASA POWER des sites, contrôle et comble les trous courts.

Entrées  : data/raw/meteo/meteo_<site>_<debut>_<fin>.csv (un par site de data/raw/sites.csv).
Sortie   : data/interim/meteo.csv  (date, site_id, variables de meteo.parameters), trié, sans doublon.

Usage :
    python -m src.preprocessing.meteo --config configs/params.yaml
"""
import argparse
from pathlib import Path

import pandas as pd

from src.common import get_logger, load_config, load_sites, meteo_period

log = get_logger("preprocessing.meteo")


def clean_daily(df: pd.DataFrame, params: list, start, end, max_gap: int):
    """Série journalière -> grille complète [start, end], trous courts (<= max_gap jours) interpolés.
    Les valeurs manquantes de NASA POWER (fill_value) doivent déjà valoir NaN.
    Utilisée par le pipeline ET par l'API d'inférence.
    Renvoie (df indexé par date, (jours absents, NaN, NaN restants))."""
    df = df.drop_duplicates("date").set_index("date").sort_index()
    full = pd.date_range(start, end, freq="D")
    n_missing_days = len(full.difference(df.index))
    df = df.reindex(full)
    df.index.name = "date"
    n_nan = int(df[params].isna().sum().sum())
    df[params] = df[params].interpolate(limit=max_gap, limit_area="inside")
    n_left = int(df[params].isna().sum().sum())
    return df, (n_missing_days, n_nan, n_left)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    params = cfg["meteo"]["parameters"]
    raw_dir = Path(cfg["paths"]["raw_meteo"])
    start, end = meteo_period(cfg)
    max_gap = cfg["preprocessing"]["meteo_max_interp_days"]

    frames = []
    for site in load_sites(cfg):
        df = pd.read_csv(raw_dir / f"meteo_{site['id']}_{start}_{end}.csv", parse_dates=["date"])
        df, (n_missing_days, n_nan, n_left) = clean_daily(df, params, start, end, max_gap)
        df["site_id"] = site["id"]
        log.info("%-12s %d jours, %d jours absents, %d NaN -> %d après interpolation (<= %d j)",
                 site["id"], len(df), n_missing_days, n_nan, n_left, max_gap)
        frames.append(df.reset_index()[["date", "site_id"] + params])

    out = pd.concat(frames, ignore_index=True)
    path = Path(cfg["paths"]["interim_meteo"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, date_format="%Y-%m-%d")
    log.info("%d lignes (%d sites) écrites dans %s", len(out), out.site_id.nunique(), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
