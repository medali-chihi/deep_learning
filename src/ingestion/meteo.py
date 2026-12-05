"""Ingestion météo + humidité du sol depuis NASA POWER.

Pour chaque site de data/raw/sites.csv (écrit par src/ingestion/sites.py) :
  1. appelle l'API NASA POWER (journalier) ;
  2. sauvegarde la réponse brute (JSON) dans data/raw/meteo/ ;
  3. convertit en CSV (une ligne par jour, une colonne par variable) ;
  4. journalise l'import dans data/raw/ingestion_log.csv.

Usage :
    python -m src.ingestion.meteo --config configs/params.yaml
"""
import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.common import append_log, load_config, load_sites, meteo_period

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("ingestion.meteo")


def fetch_site(cfg: dict, site: dict) -> dict:
    """Appelle l'API NASA POWER pour un site, avec quelques tentatives."""
    m = cfg["meteo"]
    start, end = meteo_period(cfg)
    params = {
        "parameters": ",".join(m["parameters"]),
        "community": m["community"],
        "latitude": site["lat"],
        "longitude": site["lon"],
        "start": start.replace("-", ""),
        "end": end.replace("-", ""),
        "format": "JSON",
    }
    for attempt in range(1, m["retries"] + 1):
        try:
            r = requests.get(m["api_url"], params=params, timeout=m["timeout_s"])
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            log.warning("Site %s, tentative %d/%d échouée : %s", site["id"], attempt, m["retries"], e)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Échec de l'ingestion pour le site {site['id']}")


def to_dataframe(payload: dict, site: dict, fill_value: float) -> pd.DataFrame:
    """Transforme la réponse JSON en tableau : date, site, variables."""
    data = payload["properties"]["parameter"]
    df = pd.DataFrame(data)                      # index = YYYYMMDD, colonnes = variables
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.replace(fill_value, pd.NA)           # -999 -> valeur manquante explicite
    df.insert(0, "site_id", site["id"])
    df.insert(1, "lat", site["lat"])
    df.insert(2, "lon", site["lon"])
    return df.reset_index()


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    out_dir = Path(cfg["paths"]["raw_meteo"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fill = cfg["meteo"]["fill_value"]

    for site in load_sites(cfg):
        log.info("Téléchargement NASA POWER pour %s (%.2f, %.2f)", site["id"], site["lat"], site["lon"])
        payload = fetch_site(cfg, site)

        start, end = meteo_period(cfg)    # période d'étude avancée de window_days jours
        stem = f"meteo_{site['id']}_{start}_{end}"
        (out_dir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")

        df = to_dataframe(payload, site, fill)
        df.to_csv(out_dir / f"{stem}.csv", index=False)

        n_missing = int(df[cfg["meteo"]["parameters"]].isna().sum().sum())
        log.info("  -> %d jours, %d valeurs manquantes", len(df), n_missing)

        append_log(Path(cfg["paths"]["ingestion_log"]), {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "NASA POWER",
            "site_id": site["id"],
            "start": start,
            "end": end,
            "n_rows": len(df),
            "n_missing": n_missing,
            "file": f"{stem}.csv",
        })

    log.info("Ingestion météo terminée.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
