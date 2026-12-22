"""Dataset multimodal (image Sentinel-2 + série météo/sol) et fonction collate.

- Lit uniquement data/processed produit par le pipeline (samples/, splits/{train,val,test}.csv,
  splits/norm_stats.json) : aucun prétraitement dupliqué, aucun nouveau découpage.
- Normalisation avec les statistiques du TRAIN ; pixels non clairs mis à 0 (= moyenne du train) et
  masque des pixels clairs ajouté comme dernier canal : image [C + 1, 64, 64].
- Chaque échantillon renvoie {'inputs': {m: tenseur ou None}, 'mask': {m: bool}, 'y', 'id'}.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.augment import ImageAugment, MeteoAugment

MODALITIES = ("image", "meteo")


def read_items(splits_dir, split, filters: dict = None) -> pd.DataFrame:
    """Lignes d'un ou plusieurs splits (`split` : nom ou liste), filtrées par colonne (T5 : validation croisée par
    saison, décalage géographique). La colonne dérivée `region` (préfixe de site_id) est disponible pour filtrer."""
    names = [split] if isinstance(split, str) else list(split)
    items = pd.concat([pd.read_csv(Path(splits_dir) / f"{s}.csv") for s in names], ignore_index=True)
    if "site_id" in items:
        items["region"] = items["site_id"].str.split("_").str[0]
    for col, values in (filters or {}).items():
        items = items[items[col].isin(values)]
    return items.reset_index(drop=True)


class MultimodalDataset(Dataset):
    def __init__(self, cfg: dict, split, train: bool = False, seed: int = 0, modalities=MODALITIES,
                 filters: dict = None):
        P = cfg["paths"]
        self.dir = Path(P["processed_samples"])
        self.items = read_items(P["splits_dir"], split, filters)
        stats = json.loads((Path(P["splits_dir"]) / "norm_stats.json").read_text(encoding="utf-8"))
        self.img_mean = np.array(stats["image"]["mean"], np.float32)[:, None, None]
        self.img_std = np.array(stats["image"]["std"], np.float32)[:, None, None] + 1e-6
        self.met_mean = np.array(stats["meteo"]["mean"], np.float32)
        self.met_std = np.array(stats["meteo"]["std"], np.float32) + 1e-6
        self.modalities = tuple(modalities)
        rng = np.random.default_rng(seed)
        aug = cfg.get("augment", {})
        self.tf = {"image": ImageAugment(aug.get("image", {}), rng),
                   "meteo": MeteoAugment(aug.get("meteo", {}), stats["meteo"]["features"], rng)} if train else {}
        self.cache = [self._load(i) for i in range(len(self.items))] if cfg.get("train", {}).get("preload") else None

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, i: int) -> dict:
        r = self.items.iloc[i]
        out = {"y": np.float32(r.label), "id": r.sample_id}
        with np.load(self.dir / r.sample_file) as z:
            if "image" in self.modalities:
                valid = z["valid"].astype(np.float32)
                img = (z["image"] - self.img_mean) / self.img_std
                out["image"] = np.concatenate([img * valid, valid[None]]).astype(np.float32)
            if "meteo" in self.modalities:
                out["meteo"] = ((z["meteo"] - self.met_mean) / self.met_std).astype(np.float32)
        return out

    def __getitem__(self, i: int) -> dict:
        it = self.cache[i] if self.cache is not None else self._load(i)
        inputs, mask = {}, {}
        for m in MODALITIES:
            x = it.get(m)                                   # None si la modalité est absente / non demandée
            mask[m] = x is not None
            inputs[m] = None if x is None else torch.from_numpy(self.tf[m](x) if m in self.tf else x.copy())
        return {"inputs": inputs, "mask": mask, "y": torch.tensor(it["y"]), "id": it["id"]}


def collate(batch: list) -> dict:
    """Empile par modalité. Séquences météo de longueurs différentes : complétées par des zéros + longueurs.
    Modalité absente pour un échantillon : tenseur de zéros à la bonne forme + masque à 0."""
    out = {"inputs": {}, "mask": {}, "y": torch.stack([b["y"] for b in batch]), "id": [b["id"] for b in batch]}
    for m in MODALITIES:
        present = [b["inputs"][m] for b in batch if b["inputs"][m] is not None]
        out["mask"][m] = torch.tensor([b["mask"][m] for b in batch], dtype=torch.float32)
        if not present:
            out["inputs"][m] = None
            continue
        if m == "meteo":
            T, F = max(x.shape[0] for x in present), present[0].shape[1]
            xs = torch.zeros(len(batch), T, F)
            lengths = torch.ones(len(batch), dtype=torch.long)       # 1 pour une modalité absente (évite 0)
            for i, b in enumerate(batch):
                x = b["inputs"][m]
                if x is not None:
                    xs[i, : x.shape[0]], lengths[i] = x, x.shape[0]
            out["inputs"][m], out["lengths"] = xs, lengths
        else:
            ref = present[0]
            out["inputs"][m] = torch.stack([b["inputs"][m] if b["inputs"][m] is not None
                                            else torch.zeros_like(ref) for b in batch])
    return out
