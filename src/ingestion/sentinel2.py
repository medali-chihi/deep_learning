"""Ingestion Sentinel-2 L2A (Element84 Earth Search, STAC) : un patch par site et par date.

Pour chaque site de data/raw/sites.csv (écrit par src/ingestion/sites.py) :
  1. recherche STAC des scènes couvrant le site (période + mois de saison + pré-filtre nuages) ;
  2. dédoublonnage par date (on garde la version retraitée la plus récente, puis la moins nuageuse) ;
  3. ordre de traitement aléatoire (graine = seed + index du site) pour répartir les scènes
     sur toutes les saisons, avec des dates différentes d'un site à l'autre ;
  4. lecture partielle des COG : patch N×N px sur la grille 10 m, centré sur le site ;
  5. sauvegarde .npz de TOUT patch téléchargé (valeurs BRUTES uint16 + SCL) en zone raw ;
  6. statut kept / rejected_cloud / rejected_nodata recalculé depuis la SCL à chaque run
     (changer un seuil dans la config ne demande pas de re-télécharger) ; index CSV.

Réflectance (point vérifié, voir params.yaml > sentinel2.reflectance) :
  Les COG contiennent des comptes numériques (DN). Depuis la baseline ESA 04.00 (janv. 2022),
  les produits L2A ESA intègrent un BOA_ADD_OFFSET de -1000, et les métadonnées STAC Earth Search
  annoncent offset = -0.1 pour ces items. MAIS un test sur des pixels d'eau (barrage de Sidi Salem,
  SWIR16 ~ 0) donne DN ~ 50-200 pour toutes les baselines (03.01 à 05.11) et quelle que soit la
  valeur de earthsearch:boa_offset_applied : l'offset n'est pas présent dans les pixels.
  => réflectance = DN * 1e-4 pour tous les items. Appliquer l'offset STAC (-0.1) donnerait des
     réflectances négatives. Les scale/offset STAC sont archivés dans le .npz pour traçabilité.

Usage :
    python -m src.ingestion.sentinel2 --config configs/params.yaml [--limit 3]
"""
import argparse
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window, from_bounds

from src.common import append_log, load_config, load_sites

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("ingestion.sentinel2")
logging.getLogger("rasterio").setLevel(logging.WARNING)  # masque les messages "boto3 not available"

INDEX_COLUMNS = [
    "site_id", "date", "item_id", "tile", "processing_baseline", "scene_cloud_pct",
    "boa_offset_applied", "stac_offset", "patch_cloud_frac", "patch_nodata_frac", "status", "file",
]


# --------------------------------------------------------------------------- STAC
def stac_search(cfg: dict, site: dict) -> list:
    """Toutes les scènes couvrant le point du site sur la période (pagination suivie)."""
    s2 = cfg["sentinel2"]
    url = s2["stac_url"].rstrip("/") + "/search"
    body = {
        "collections": [s2["collection"]],
        "intersects": {"type": "Point", "coordinates": [site["lon"], site["lat"]]},
        "datetime": f"{cfg['period']['start']}T00:00:00Z/{cfg['period']['end']}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": s2["max_scene_cloud_pct"]}},
        "limit": s2["page_limit"],
    }
    feats = []
    while True:
        for attempt in range(1, s2["retries"] + 1):
            try:
                r = requests.post(url, json=body, timeout=s2["timeout_s"])
                r.raise_for_status()
                page = r.json()
                break
            except requests.RequestException as e:
                log.warning("STAC %s, tentative %d/%d : %s", site["id"], attempt, s2["retries"], e)
                if attempt == s2["retries"]:
                    raise
        feats += page["features"]
        nxt = [link for link in page.get("links", []) if link.get("rel") == "next"]
        if not nxt:
            return feats
        body = nxt[0].get("body", body)


def select_candidates(cfg: dict, feats: list, seed: int) -> list:
    """Filtre les mois de saison, dédoublonne par date, mélange avec graine fixée."""
    months = set(cfg["sentinel2"]["season_months"])
    by_date = {}
    for f in feats:
        p = f["properties"]
        date = p["datetime"][:10]
        if int(date[5:7]) not in months:
            continue
        version = int(f["id"].split("_")[-2])          # S2A_32SNF_20200129_1_L2A -> 1
        key = (-version, p.get("eo:cloud_cover", 100))  # retraité d'abord, puis moins nuageux
        if date not in by_date or key < by_date[date][0]:
            by_date[date] = (key, f)
    cands = [v[1] for _, v in sorted(by_date.items())]
    random.Random(seed).shuffle(cands)
    return cands


# --------------------------------------------------------------------------- lecture COG
def patch_window_bounds(href: str, lon: float, lat: float, size: int):
    """Emprise (CRS de la tuile) d'un patch size×size px de la grille 10 m centré sur le site."""
    with rasterio.open(href) as ds:
        (x,), (y,) = warp_transform("EPSG:4326", ds.crs, [lon], [lat])
        row, col = ds.index(x, y)
        win = Window(col - size // 2, row - size // 2, size, size)
        return rasterio.windows.bounds(win, ds.transform)


def read_patch(href: str, bounds, size: int, resampling: Resampling) -> np.ndarray:
    """Lecture partielle (HTTP range) d'une emprise, rééchantillonnée en size×size."""
    with rasterio.open(href) as ds:
        win = from_bounds(*bounds, transform=ds.transform)
        return ds.read(1, window=win, out_shape=(size, size), resampling=resampling,
                       boundless=True, fill_value=0)


def fetch_item(cfg: dict, item: dict, site: dict):
    s2 = cfg["sentinel2"]
    size = s2["patch_size_px"]
    resampling = Resampling[s2["resampling"]]
    assets = item["assets"]
    bounds = patch_window_bounds(assets[s2["bands"][0]]["href"], site["lon"], site["lat"], size)
    hrefs = [assets[b]["href"] for b in s2["bands"]] + [assets[s2["scl_asset"]]["href"]]
    with ThreadPoolExecutor(max_workers=s2["n_threads"]) as pool:
        arrays = list(pool.map(lambda h: read_patch(h, bounds, size, resampling), hrefs))
    bands = np.stack(arrays[:-1]).astype(np.uint16)
    scl = arrays[-1].astype(np.uint8)
    rb = [assets[b]["raster:bands"][0] for b in s2["bands"]]
    scale = np.array([r.get("scale", 1.0) for r in rb], dtype=np.float32)
    offset = np.array([r.get("offset", 0.0) for r in rb], dtype=np.float32)
    return bands, scl, scale, offset, bounds


def patch_status(cfg: dict, scl: np.ndarray):
    """Fractions nuage / no-data (SCL) et décision de rejet, selon les seuils de la config."""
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


def load_cached(path: Path, item_id: str, site: dict):
    """SCL d'un patch déjà téléchargé (même item, même position du site), sinon None."""
    if not path.exists():
        return None
    with np.load(path) as z:
        if "site_lat" not in z.files or str(z["item_id"]) != item_id:
            return None
        if not np.allclose([z["site_lat"], z["site_lon"]], [site["lat"], site["lon"]], atol=1e-6):
            return None                                # le site a été déplacé : re-télécharger
        return z["scl"]


# --------------------------------------------------------------------------- journal
def process_site(cfg: dict, site: dict, out_dir: Path, max_kept: int, seed: int) -> list:
    s2 = cfg["sentinel2"]
    feats = stac_search(cfg, site)
    cands = select_candidates(cfg, feats, seed)
    log.info("%s : %d items STAC -> %d dates candidates (saison, dédoublonnées)",
             site["id"], len(feats), len(cands))
    rows, kept = [], 0
    for item in cands:
        if kept >= max_kept:
            break
        p = item["properties"]
        date = p["datetime"][:10]
        rel = f"{site['id']}/{site['id']}_{date}.npz"
        path = out_dir / rel
        row = {
            "site_id": site["id"], "date": date, "item_id": item["id"],
            "tile": item["id"].split("_")[1], "processing_baseline": p.get("s2:processing_baseline"),
            "scene_cloud_pct": round(p.get("eo:cloud_cover", np.nan), 2),
            "boa_offset_applied": p.get("earthsearch:boa_offset_applied"),
            "stac_offset": item["assets"][s2["bands"][0]]["raster:bands"][0].get("offset", 0.0),
            "patch_cloud_frac": np.nan, "patch_nodata_frac": np.nan, "status": "", "file": "",
        }
        scl = load_cached(path, item["id"], site)
        source = "cache"
        if scl is None:
            try:
                bands, scl, scale, offset, bounds = fetch_item(cfg, item, site)
            except Exception as e:  # réseau, asset manquant...
                log.warning("  %s %s : erreur de lecture (%s)", site["id"], date, e)
                row["status"] = "error"
                rows.append(row)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path, bands=bands, scl=scl, band_names=np.array(s2["bands"]),
                stac_scale=scale, stac_offset=offset, bounds=np.array(bounds),
                crs=np.array(f"EPSG:{p.get('proj:epsg')}"), item_id=np.array(item["id"]),
                date=np.array(date), processing_baseline=np.array(str(p.get("s2:processing_baseline"))),
                boa_offset_applied=np.array(bool(p.get("earthsearch:boa_offset_applied"))),
                site_lat=np.array(site["lat"]), site_lon=np.array(site["lon"]),
            )
            source = "téléchargé"
        cloud, nodata, status = patch_status(cfg, scl)
        row.update(patch_cloud_frac=round(cloud, 4), patch_nodata_frac=round(nodata, 4),
                   status=status, file=rel)
        kept += status == "kept"
        log.info("  %s %s [%s, baseline %s, %s] nuages=%.0f%% nodata=%.0f%% -> %s",
                 site["id"], date, row["tile"], row["processing_baseline"], source,
                 100 * cloud, 100 * nodata, status)
        rows.append(row)
    return rows


def main(config_path: str, limit: int = None) -> None:
    cfg = load_config(config_path)
    out_dir = Path(cfg["paths"]["raw_sentinel2"])
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.csv"
    max_kept = limit if limit is not None else cfg["sentinel2"]["max_scenes_per_site"]

    all_rows = []
    with rasterio.Env(**cfg["sentinel2"]["gdal_env"]):
        for i, site in enumerate(load_sites(cfg)):
            rows = process_site(cfg, site, out_dir, max_kept, seed=cfg["seed"] + i)
            all_rows += rows
            status = pd.Series([r["status"] for r in rows]).value_counts().to_dict()
            n_kept = status.get("kept", 0)
            log.info("%s : %d tentés, %d gardés, statuts=%s", site["id"], len(rows), n_kept, status)
            append_log(Path(cfg["paths"]["ingestion_log"]), {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": "Sentinel-2 L2A (Earth Search)",
                "site_id": site["id"],
                "start": cfg["period"]["start"],
                "end": cfg["period"]["end"],
                "n_rows": n_kept,                 # patchs gardés
                "n_missing": len(rows) - n_kept,  # patchs rejetés / en erreur
                "file": "sentinel2/index.csv",
            })

    df = pd.DataFrame(all_rows, columns=INDEX_COLUMNS).sort_values(["site_id", "date"])
    df.to_csv(index_path, index=False)

    n_tried = len(df)
    n_kept = int((df["status"] == "kept").sum())
    log.info("Index : %s", index_path)
    log.info("Bilan : %d patchs tentés, %d gardés, taux de rejet = %.1f %%",
             n_tried, n_kept, 100 * (1 - n_kept / max(n_tried, 1)))
    log.info("Statuts : %s", df["status"].value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="nb max de patchs GARDÉS par site (test) ; défaut = config")
    a = parser.parse_args()
    main(a.config, a.limit)
