"""Fixtures partagées : mini jeu au format exact de data/processed."""
import copy
import json

import numpy as np
import pytest

from src.common import load_config

BASE = load_config("configs/params.yaml")
C_IMG, T, F = 9, 30, 9
FEATS = BASE["meteo"]["parameters"]


@pytest.fixture
def processed(tmp_path):
    """Mini jeu au format exact de data/processed (samples + splits + norm_stats), 16 échantillons par split."""
    cfg = copy.deepcopy(BASE)
    P = cfg["paths"]
    P.update(processed_samples=str(tmp_path / "samples"), splits_dir=str(tmp_path / "splits"),
             models_dir=str(tmp_path / "models"), runs_dir=str(tmp_path / "runs"))
    (tmp_path / "samples").mkdir()
    (tmp_path / "splits").mkdir()
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        rows = []
        for k in range(16):
            sid, y = f"{split}_{k}", k % 2
            np.savez(tmp_path / "samples" / f"{sid}.npz",
                     image=(rng.random((C_IMG, 64, 64)) + 0.5 * y).astype(np.float32),
                     valid=np.ones((64, 64), bool), meteo=(rng.random((T, F)) - 0.5 * y).astype(np.float32),
                     label=np.int64(y))
            rows.append(f"{sid},{y},{sid}.npz")
        (tmp_path / "splits" / f"{split}.csv").write_text("sample_id,label,sample_file\n" + "\n".join(rows))
    (tmp_path / "splits" / "norm_stats.json").write_text(json.dumps({
        "image": {"channels": [f"c{i}" for i in range(C_IMG)], "mean": [0.5] * C_IMG, "std": [0.3] * C_IMG},
        "meteo": {"features": FEATS, "mean": [0.5] * F, "std": [0.3] * F}}))
    cfg["train"].update(epochs=2, batch_size=8, preload=False)
    return cfg


