"""Chargement des échantillons préparés (data/processed) pour PyTorch.

- Normalisation par canal avec les statistiques du TRAIN (splits/norm_stats.json) : pas de fuite.
- Pixels non clairs (nuage / no-data) mis à 0 après normalisation (= moyenne du train),
  et le masque de validité est ajouté comme canal supplémentaire : image [C + 1, 64, 64].
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class StressDataset(Dataset):
    def __init__(self, cfg: dict, split: str):
        P = cfg["paths"]
        self.dir = Path(P["processed_samples"])
        self.index = pd.read_csv(Path(P["splits_dir"]) / f"{split}.csv")
        stats = json.loads((Path(P["splits_dir"]) / "norm_stats.json").read_text(encoding="utf-8"))
        self.img_mean = np.array(stats["image"]["mean"], np.float32)[:, None, None]
        self.img_std = np.array(stats["image"]["std"], np.float32)[:, None, None] + 1e-6
        self.met_mean = np.array(stats["meteo"]["mean"], np.float32)
        self.met_std = np.array(stats["meteo"]["std"], np.float32) + 1e-6

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        r = self.index.iloc[i]
        with np.load(self.dir / r.sample_file) as z:
            img = (z["image"] - self.img_mean) / self.img_std
            valid = z["valid"].astype(np.float32)
            met = (z["meteo"] - self.met_mean) / self.met_std
            y = np.float32(z["label"])
        img = np.concatenate([img * valid, valid[None]]).astype(np.float32)
        return {"image": torch.from_numpy(img), "meteo": torch.from_numpy(met.astype(np.float32)),
                "image_present": torch.tensor(1.0), "label": torch.tensor(y), "sample_id": r.sample_id}
