"""Passe avant + un pas d'entraînement sur un VRAI batch issu du pipeline (vérification des dimensions).

Usage :
    python -m src.fusion.smoke --config configs/params.yaml
"""
import argparse

import torch
from torch.utils.data import DataLoader

from src.common import get_logger, load_config
from src.fusion.dataset import StressDataset
from src.fusion.model import StressFusionNet, count_parameters, fusion_loss

log = get_logger("fusion.smoke")


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    torch.manual_seed(cfg["seed"])
    ds = StressDataset(cfg, "train")
    batch = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
    c_img, n_feat = batch["image"].shape[1], batch["meteo"].shape[2]
    log.info("Batch réel : image %s, météo %s, labels %s", tuple(batch["image"].shape),
             tuple(batch["meteo"].shape), batch["label"].tolist())
    for fusion in ("gmu", "concat", "film"):
        model = StressFusionNet(c_img, n_feat, fusion=fusion)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        out = model(batch["image"], batch["meteo"], batch["image_present"])
        loss = fusion_loss(out, batch["label"], pos_weight=3.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            out = model(batch["image"], batch["meteo"])
        gate = "" if out["gate"] is None else f", porte z moyenne = {out['gate'].mean():.3f}"
        log.info("%-6s : %7d paramètres, logit %s, perte = %.4f%s",
                 fusion, count_parameters(model), tuple(out["logit"].shape), loss.item(), gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
