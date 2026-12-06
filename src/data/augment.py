"""Augmentations par modalité, appliquées à l'entraînement uniquement.

Cohérence avec le label (stress = NDMI moyen du patch bas ET pluie sur 30 j basse) :
- image : symétries horizontale / verticale et rotations de 90°. Elles ne changent ni la moyenne du
  patch ni aucune valeur de pixel, donc le NDMI moyen, et donc le label, restent exacts. Le masque des
  pixels clairs (dernier canal) subit la même transformation que les bandes. Pas de recadrage ni de
  changement d'intensité : ils modifieraient le NDMI moyen du patch.
- météo : petit bruit gaussien (en unités normalisées) sur les variables qui n'entrent pas dans le
  label. La pluie (PRECTOTCORR) n'est jamais bruitée : son cumul sur 30 j définit le label.
"""
import numpy as np


class ImageAugment:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.c, self.rng = cfg, rng

    def __call__(self, x: np.ndarray) -> np.ndarray:            # x : [C, H, W], masque inclus
        if self.c.get("hflip") and self.rng.random() < 0.5:
            x = x[:, :, ::-1]
        if self.c.get("vflip") and self.rng.random() < 0.5:
            x = x[:, ::-1, :]
        if self.c.get("rot90"):
            x = np.rot90(x, k=int(self.rng.integers(4)), axes=(1, 2))
        return np.ascontiguousarray(x)


class MeteoAugment:
    def __init__(self, cfg: dict, features: list, rng: np.random.Generator):
        self.std, self.rng = cfg.get("noise_std", 0.0), rng
        self.cols = np.array([f not in set(cfg.get("exclude", [])) for f in features])

    def __call__(self, x: np.ndarray) -> np.ndarray:            # x : [T, F] normalisé
        if self.std <= 0:
            return x
        noise = self.rng.normal(0, self.std, size=x.shape).astype(np.float32)
        return x + noise * self.cols[None, :]
