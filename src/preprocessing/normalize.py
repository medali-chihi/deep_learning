"""Normalisation des entrées du modèle avec les statistiques du TRAIN (splits/norm_stats.json).

Sans dépendance à PyTorch : utilisée par le Dataset d'entraînement (src/data/dataset.py) ET par l'API
d'inférence (src/serving/features.py). Une seule implémentation = même représentation dans les deux contextes.
  - image : (x - moyenne) / écart-type par canal ; pixels non clairs mis à 0 (= moyenne du train) ;
            masque des pixels clairs ajouté comme dernier canal -> [C + 1, H, W] ;
  - météo : (x - moyenne) / écart-type par variable -> [T, F].
"""
import json
from pathlib import Path

import numpy as np


class NormStats:
    def __init__(self, stats: dict):
        self.raw = stats
        self.img_mean = np.array(stats["image"]["mean"], np.float32)[:, None, None]
        self.img_std = np.array(stats["image"]["std"], np.float32)[:, None, None] + 1e-6
        self.met_mean = np.array(stats["meteo"]["mean"], np.float32)
        self.met_std = np.array(stats["meteo"]["std"], np.float32) + 1e-6
        self.meteo_features = list(stats["meteo"]["features"])
        self.image_channels = list(stats["image"].get("channels", []))

    @classmethod
    def from_file(cls, path) -> "NormStats":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def image(self, image: np.ndarray, valid: np.ndarray) -> np.ndarray:
        v = valid.astype(np.float32)
        img = (image - self.img_mean) / self.img_std
        return np.concatenate([img * v, v[None]]).astype(np.float32)

    def meteo(self, meteo: np.ndarray) -> np.ndarray:
        return ((meteo - self.met_mean) / self.met_std).astype(np.float32)
