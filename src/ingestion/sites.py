"""Sélection des sites d'étude (parcelles cropland) avec ESA WorldCover.

Entrées  : configs/params.yaml (sites initiaux, régions, seuils de sites_selection)
           + ESA WorldCover 10 m (COG public sur S3, lecture partielle, sans compte).
Sorties  : data/raw/sites.csv (liste finale lue par les autres étapes)
           + data/raw/worldcover/cropland_grid.npz (fraction cropland par carré de patch)
           + une ligne par région dans data/raw/ingestion_log.csv.

Méthode :
  1. mosaïque WorldCover sur l'emprise des régions ;
  2. découpage en carrés de la taille d'un patch Sentinel-2 (patch_size_px × 10 m) ;
     un carré est candidat si fraction(classe 40) >= min_cropland_frac (et centre en classe 40) ;
  3. chaque site initial est gardé s'il est valide, sinon remplacé par le candidat le plus proche
     (<= max_replace_km) en respectant l'espacement minimal ;
  4. complément par tirage aléatoire (graine fixée) parmi les candidats de chaque région,
     jusqu'à n_sites par région, avec espacement >= min_spacing_km.

Usage :
    python -m src.ingestion.sites --config configs/params.yaml
"""
import argparse
import logging
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge

from src.common import append_log, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("ingestion.sites")
logging.getLogger("rasterio").setLevel(logging.WARNING)

EARTH_KM_PER_DEG = 111.32


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def worldcover_tiles(lat_min, lat_max, lon_min, lon_max) -> list:
    """Noms des tuiles WorldCover 3°×3° (ex. N36E009) couvrant l'emprise."""
    tiles = []
    for la in range(3 * math.floor(lat_min / 3), 3 * math.floor(lat_max / 3) + 1, 3):
        for lo in range(3 * math.floor(lon_min / 3), 3 * math.floor(lon_max / 3) + 1, 3):
            tiles.append(f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    return tiles


def read_worldcover(cfg: dict):
    """Mosaïque WorldCover (uint8) sur l'emprise de toutes les régions."""
    sel = cfg["sites_selection"]
    regs = sel["regions"].values()
    lat_min, lat_max = min(r["lat"][0] for r in regs), max(r["lat"][1] for r in regs)
    lon_min, lon_max = min(r["lon"][0] for r in regs), max(r["lon"][1] for r in regs)
    tiles = worldcover_tiles(lat_min, lat_max, lon_min, lon_max)
    log.info("WorldCover %s, tuiles %s, emprise lat [%.2f, %.2f] lon [%.2f, %.2f]",
             sel["worldcover_version"], tiles, lat_min, lat_max, lon_min, lon_max)
    srcs = [rasterio.open(sel["worldcover_url"].format(tile=t)) for t in tiles]
    try:
        arr, transform = merge(srcs, bounds=(lon_min, lat_min, lon_max, lat_max), nodata=0)
    finally:
        for s in srcs:
            s.close()
    return arr[0], transform


class CroplandMap:
    """Accès à la carte WorldCover : fraction cropland autour d'un point et grille de candidats."""

    def __init__(self, cfg: dict, arr: np.ndarray, transform):
        sel = cfg["sites_selection"]
        self.cls = sel["cropland_class"]
        self.arr, self.t = arr, transform
        side_km = cfg["sentinel2"]["patch_size_px"] * 10 / 1000          # 64 px × 10 m = 0.64 km
        lat_c = transform.f + transform.e * arr.shape[0] / 2
        self.h = max(1, round(side_km / EARTH_KM_PER_DEG / abs(transform.e)))                  # lignes
        self.w = max(1, round(side_km / (EARTH_KM_PER_DEG * math.cos(math.radians(lat_c))) / transform.a))

    def stats_at(self, lat: float, lon: float):
        """(fraction cropland du carré du patch centré sur le point, classe du pixel central)."""
        row, col = rasterio.transform.rowcol(self.t, lon, lat)
        r0, c0 = row - self.h // 2, col - self.w // 2
        if r0 < 0 or c0 < 0 or r0 + self.h > self.arr.shape[0] or c0 + self.w > self.arr.shape[1]:
            return np.nan, -1
        win = self.arr[r0:r0 + self.h, c0:c0 + self.w]
        return float(np.mean(win == self.cls)), int(self.arr[row, col])

    def grid(self):
        """Carrés non chevauchants : centres (lat, lon), fraction cropland, classe centrale."""
        nr, nc = self.arr.shape[0] // self.h, self.arr.shape[1] // self.w
        a = self.arr[:nr * self.h, :nc * self.w] == self.cls
        frac = a.reshape(nr, self.h, nc, self.w).mean(axis=(1, 3))
        rows = np.arange(nr) * self.h + self.h // 2
        cols = np.arange(nc) * self.w + self.w // 2
        center_cls = self.arr[np.ix_(rows, cols)]
        lon = self.t.c + (cols + 0.5) * self.t.a
        lat = self.t.f + (rows + 0.5) * self.t.e
        lat_g, lon_g = np.meshgrid(lat, lon, indexing="ij")
        return lat_g, lon_g, frac, center_cls


def is_valid(sel: dict, frac: float, center_cls: int) -> bool:
    ok = not np.isnan(frac) and frac >= sel["min_cropland_frac"]
    if sel["require_center_cropland"]:
        ok = ok and center_cls == sel["cropland_class"]
    return bool(ok)


def far_enough(sel: dict, lat: float, lon: float, chosen: list) -> bool:
    if not chosen:
        return True
    d = haversine_km(lat, lon, np.array([c["lat"] for c in chosen]), np.array([c["lon"] for c in chosen]))
    return bool(d.min() >= sel["min_spacing_km"])


def in_region(reg: dict, lat, lon):
    return (reg["lat"][0] <= lat) & (lat <= reg["lat"][1]) & (reg["lon"][0] <= lon) & (lon <= reg["lon"][1])


def select_sites(cfg: dict, cmap: CroplandMap) -> pd.DataFrame:
    sel = cfg["sites_selection"]
    lat_g, lon_g, frac_g, cls_g = cmap.grid()
    valid = (frac_g >= sel["min_cropland_frac"])
    if sel["require_center_cropland"]:
        valid &= cls_g == sel["cropland_class"]
    cand = pd.DataFrame({"lat": lat_g[valid], "lon": lon_g[valid], "frac": frac_g[valid], "cls": cls_g[valid]})
    log.info("Grille : %d carrés de %d×%d px, %d candidats cropland (%.1f %%)",
             frac_g.size, cmap.h, cmap.w, len(cand), 100 * len(cand) / frac_g.size)

    chosen = []
    # 1) sites initiaux valides (prioritaires : ils fixent l'espacement)
    initial = []
    for s in cfg["sites"]:
        frac, c = cmap.stats_at(s["lat"], s["lon"])
        initial.append((s, frac, c, is_valid(sel, frac, c)))
    for s, frac, c, ok in initial:
        log.info("Site initial %-12s (%.4f, %.4f) cropland=%.2f centre=%d -> %s",
                 s["id"], s["lat"], s["lon"], frac, c, "valide" if ok else "à remplacer")
        if ok:
            chosen.append(dict(site_id=s["id"], region=s["id"].split("_")[0], lat=s["lat"], lon=s["lon"],
                               cropland_frac=frac, center_class=c, origin="initial",
                               initial_lat=s["lat"], initial_lon=s["lon"], dist_from_initial_km=0.0))
    # 2) remplacement des sites initiaux invalides par le candidat valide le plus proche
    for s, frac, c, ok in initial:
        if ok:
            continue
        region = s["id"].split("_")[0]
        reg = sel["regions"][region]
        d = haversine_km(s["lat"], s["lon"], cand["lat"].values, cand["lon"].values)
        repl = None
        for i in np.argsort(d):
            if d[i] > sel["max_replace_km"]:
                break
            r = cand.iloc[i]
            if in_region(reg, r.lat, r.lon) and far_enough(sel, r.lat, r.lon, chosen):
                repl = (r, d[i])
                break
        if repl is None:
            log.warning("  %s : aucun remplaçant à moins de %.1f km, sera complété par tirage",
                        s["id"], sel["max_replace_km"])
            continue
        r, dist = repl
        chosen.append(dict(site_id=s["id"], region=region, lat=r.lat, lon=r.lon, cropland_frac=r.frac,
                           center_class=int(r.cls), origin="replaced", initial_lat=s["lat"],
                           initial_lon=s["lon"], dist_from_initial_km=round(float(dist), 2)))
        log.info("  %s remplacé par (%.5f, %.5f), à %.2f km, cropland=%.2f",
                 s["id"], r.lat, r.lon, dist, r.frac)
    # 3) complément aléatoire (graine fixée) par région
    rng = random.Random(cfg["seed"])
    for region, reg in sel["regions"].items():
        pool = cand[in_region(reg, cand["lat"], cand["lon"])].reset_index(drop=True)
        order = list(range(len(pool)))
        rng.shuffle(order)
        used = {c["site_id"] for c in chosen}
        k = 1
        for i in order:
            if sum(c["region"] == region for c in chosen) >= reg["n_sites"]:
                break
            r = pool.iloc[i]
            if not far_enough(sel, r.lat, r.lon, chosen):
                continue
            while f"{region}_{k:02d}" in used:
                k += 1
            sid = f"{region}_{k:02d}"
            used.add(sid)
            chosen.append(dict(site_id=sid, region=region, lat=r.lat, lon=r.lon, cropland_frac=r.frac,
                               center_class=int(r.cls), origin="new", initial_lat=np.nan,
                               initial_lon=np.nan, dist_from_initial_km=np.nan))
        n = sum(c["region"] == region for c in chosen)
        log.info("Région %s : %d candidats, %d sites retenus (objectif %d)", region, len(pool), n, reg["n_sites"])
        if n < reg["n_sites"]:
            log.warning("  objectif non atteint pour %s", region)

    df = pd.DataFrame(chosen).sort_values("site_id").reset_index(drop=True)
    df["lat"] = df["lat"].round(5)
    df["lon"] = df["lon"].round(5)
    df["cropland_frac"] = df["cropland_frac"].round(3)
    return df, (lat_g, lon_g, frac_g)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    with rasterio.Env(**cfg["sentinel2"]["gdal_env"]):
        arr, transform = read_worldcover(cfg)
    cmap = CroplandMap(cfg, arr, transform)
    df, (lat_g, lon_g, frac_g) = select_sites(cfg, cmap)

    out = Path(cfg["paths"]["sites_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    wc_dir = Path(cfg["paths"]["raw_worldcover"])
    wc_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wc_dir / "cropland_grid.npz", lat=lat_g, lon=lon_g, cropland_frac=frac_g.astype(np.float32))

    d = haversine_km(df.lat.values[:, None], df.lon.values[:, None], df.lat.values[None], df.lon.values[None])
    np.fill_diagonal(d, np.inf)
    log.info("%d sites écrits dans %s ; espacement minimal observé = %.2f km", len(df), out, d.min())
    for region, g in df.groupby("region"):
        append_log(Path(cfg["paths"]["ingestion_log"]), {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": f"ESA WorldCover {cfg['sites_selection']['worldcover_version']}",
            "site_id": f"{region} (sélection)",
            "start": "", "end": "",
            "n_rows": len(g),
            "n_missing": int((g.origin == "replaced").sum()),   # sites initiaux remplacés
            "file": str(out.name),
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
