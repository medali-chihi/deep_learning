"""Entrées brutes -> tenseurs du modèle, avec EXACTEMENT les fonctions du pipeline d'entraînement.

  image : patch Sentinel-2 au format de l'ingestion (bands uint16 [10, 64, 64], scl [64, 64], band_names)
          -> src.preprocessing.sentinel2.patch_status    (même règle de rejet nuage / no-data)
          -> src.preprocessing.sentinel2.process_arrays  (DN -> réflectance, NDVI, NDMI, masque valide)
          -> src.alignment.build_samples.image_channels  (bandes du label retirées + NDVI)
          -> src.preprocessing.normalize.NormStats.image (statistiques du train, masque en dernier canal)
  météo : série journalière NASA POWER (date + 9 variables, -999 = manquant)
          -> src.preprocessing.meteo.clean_daily         (grille complète, trous <= 3 j interpolés)
          -> src.alignment.build_samples.meteo_window    (fenêtre [t - 30, t - 1], date de l'image exclue)
          -> src.preprocessing.normalize.NormStats.meteo

Aucune dépendance à PyTorch : ce module tourne dans l'image Docker de l'API. Le test
tests/test_t6_serving.py vérifie que ces entrées sont identiques à celles du Dataset d'entraînement.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.alignment.build_samples import image_channels, meteo_window
from src.preprocessing.meteo import clean_daily
from src.preprocessing.normalize import NormStats
from src.preprocessing.sentinel2 import patch_status, process_arrays


class InputError(ValueError):
    """Entrée valide sur la forme mais inutilisable (message destiné au client de l'API)."""

    def __init__(self, message: str, field: str):
        super().__init__(message)
        self.field = field


@dataclass
class ImageFeatures:
    x: Optional[np.ndarray]          # [C + 1, 64, 64] normalisé, None si le patch est rejeté
    status: str                      # kept | rejected_cloud | rejected_nodata
    cloud_frac: float
    nodata_frac: float
    channel_means: list = field(default_factory=list)   # moyennes des canaux normalisés (pixels valides) : monitoring


@dataclass
class MeteoFeatures:
    x: np.ndarray                    # [T, F] normalisé
    raw: np.ndarray                  # [T, F] en unités physiques
    start: str
    end: str
    n_interpolated: int


class FeatureBuilder:
    """`cfg` : sous-ensemble de params.yaml embarqué dans le paquet du modèle (sentinel2, preprocessing,
    alignment, meteo) ; `stats` : statistiques de normalisation du train embarquées elles aussi."""

    def __init__(self, cfg: dict, stats: NormStats):
        self.cfg, self.stats = cfg, stats
        self.params = list(cfg["meteo"]["parameters"])
        self.days = int(cfg["alignment"]["window_days"])

    # ------------------------------------------------------------------ image
    def image(self, bands: np.ndarray, scl: np.ndarray, band_names) -> ImageFeatures:
        cloud, nodata, status = patch_status(self.cfg, scl)
        if status != "kept":
            return ImageFeatures(None, status, cloud, nodata)
        p = process_arrays(self.cfg, bands, scl, list(band_names))
        image, _ = image_channels(self.cfg, p["refl"], {"ndvi": p["ndvi"], "ndmi": p["ndmi"]}, p["band_names"])
        x = self.stats.image(image, p["valid"])
        v = p["valid"].astype(bool)
        means = [float(c[v].mean()) if v.any() else 0.0 for c in x[:-1]]
        return ImageFeatures(x, status, cloud, nodata, means)

    # ------------------------------------------------------------------ météo
    def meteo(self, df: pd.DataFrame, date: pd.Timestamp) -> MeteoFeatures:
        """`df` : colonnes date + variables ; valeurs manquantes = NaN (ou fill_value NASA POWER)."""
        df = df[["date"] + self.params].copy()
        df["date"] = pd.to_datetime(df["date"])
        df[self.params] = df[self.params].astype(float).replace(float(self.cfg["meteo"]["fill_value"]), np.nan)
        start, end = df["date"].min(), df["date"].max()
        clean, (_, n_nan, n_left) = clean_daily(df, self.params, start, end,
                                                 int(self.cfg["preprocessing"]["meteo_max_interp_days"]))
        w = meteo_window(clean, pd.Timestamp(date), self.days)
        if len(w) != self.days:
            raise InputError(f"la série météo doit couvrir les {self.days} jours qui précèdent la date de l'image "
                             f"({(date - pd.Timedelta(days=self.days)):%Y-%m-%d} -> "
                             f"{(date - pd.Timedelta(days=1)):%Y-%m-%d}) ; {len(w)} jour(s) disponible(s)", "meteo")
        if w[self.params].isna().any().any():
            bad = w[self.params].isna().sum()
            raise InputError("valeurs météo manquantes non comblables (trou de plus de "
                             f"{self.cfg['preprocessing']['meteo_max_interp_days']} jours) : "
                             + ", ".join(f"{k} ({int(v)} j)" for k, v in bad[bad > 0].items()), "meteo")
        raw = w[self.params].to_numpy(np.float32)
        return MeteoFeatures(self.stats.meteo(raw), raw, f"{w.index.min():%Y-%m-%d}", f"{w.index.max():%Y-%m-%d}",
                             int(n_nan - n_left))


def preprocessing_config(cfg: dict) -> dict:
    """Sous-ensemble de params.yaml nécessaire à l'inférence (embarqué dans le paquet du modèle)."""
    return {k: cfg[k] for k in ("sentinel2", "preprocessing", "alignment", "meteo")}
