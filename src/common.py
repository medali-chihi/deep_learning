"""Utilitaires partagés par toutes les étapes : config, journal d'ingestion, liste des sites."""
import csv
from pathlib import Path

import pandas as pd
import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def append_log(log_path: Path, row: dict) -> None:
    """Ajoute une ligne au journal d'ingestion (CSV, en-tête créé au premier appel)."""
    new = not log_path.exists()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def meteo_period(cfg: dict):
    """Période météo = période d'étude avancée de window_days jours (fenêtre complète dès la 1re image)."""
    start = pd.Timestamp(cfg["period"]["start"]) - pd.Timedelta(days=cfg["alignment"]["window_days"])
    return start.strftime("%Y-%m-%d"), cfg["period"]["end"]


def season_of(date, start_month: int) -> str:
    """Saison agricole d'une date : nov 2021 -> '2021-2022', mars 2022 -> '2021-2022'."""
    d = pd.Timestamp(date)
    y = d.year if d.month >= start_month else d.year - 1
    return f"{y}-{y + 1}"


def get_logger(name: str):
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    return logging.getLogger(name)


def load_sites(cfg: dict) -> list:
    """Liste finale des sites (écrite par src/ingestion/sites.py), dans l'ordre du fichier."""
    path = Path(cfg["paths"]["sites_csv"])
    if not path.exists():
        raise FileNotFoundError(f"{path} absent : lancer d'abord  python -m src.ingestion.sites")
    df = pd.read_csv(path)
    return [{"id": r.site_id, "lat": float(r.lat), "lon": float(r.lon)} for r in df.itertuples()]
