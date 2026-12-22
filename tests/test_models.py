"""Tests du modèle (T4, C.3) : dimensions sur un batch du DataLoader, modalité manquante,
sur-apprentissage d'un batch, reproductibilité ; plus collate et augmentations."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from src.common import load_config
from src.data.augment import ImageAugment, MeteoAugment
from src.data.dataset import MultimodalDataset, collate
from src.models.multimodal import MultimodalModel, compute_loss
from src.train import fit, make_loader

BASE = load_config("configs/params.yaml")
C_IMG, T, F = 9, 30, 9
FEATS = BASE["meteo"]["parameters"]
DIMS = {"image": C_IMG + 1, "meteo": F}
VARIANTS = list(BASE["model"]["variants"])


def real_batch(cfg, n=8):
    return next(iter(make_loader(MultimodalDataset(cfg, "train"), n, False, 0)))


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_shapes_on_dataloader_batch(processed, variant):
    b = real_batch(processed)
    assert b["inputs"]["image"].shape == (8, C_IMG + 1, 64, 64) and b["inputs"]["meteo"].shape == (8, T, F)
    out = MultimodalModel(BASE["model"], variant, DIMS).eval()(b["inputs"], b["mask"], b["lengths"])
    assert out["logit"].shape == (8,) and torch.isfinite(out["logit"]).all()
    assert (out["gate"] is not None) == (variant == "gmu")


@pytest.mark.parametrize("variant", ["late", "concat", "gmu"])
@pytest.mark.parametrize("absent", ["image", "meteo"])
def test_missing_modality(processed, variant, absent):
    b = real_batch(processed)
    model = MultimodalModel(BASE["model"], variant, DIMS).eval()
    inputs, mask = dict(b["inputs"]), dict(b["mask"])
    inputs[absent], mask[absent] = None, torch.zeros(8)
    out = model(inputs, mask, b["lengths"])
    assert out["logit"].shape == (8,) and torch.isfinite(out["logit"]).all()
    # sortie indépendante du contenu de la modalité absente (jeton appris / tête de la modalité présente)
    inputs2 = dict(inputs)
    out2 = model(inputs2, mask, b["lengths"])
    assert torch.allclose(out["logit"], out2["logit"])


def test_missing_modality_ignores_its_content(processed):
    b = real_batch(processed)
    model = MultimodalModel(BASE["model"], "gmu", DIMS).eval()
    mask = dict(b["mask"], image=torch.zeros(8))
    o1 = model(b["inputs"], mask, b["lengths"])
    noisy = dict(b["inputs"], image=torch.randn_like(b["inputs"]["image"]))
    o2 = model(noisy, mask, b["lengths"])
    assert torch.allclose(o1["logit"], o2["logit"])


@pytest.mark.parametrize("variant", VARIANTS)
def test_overfit_one_batch(processed, variant):
    torch.manual_seed(0)
    cfg_m = copy.deepcopy(BASE["model"])
    cfg_m["head"]["dropout"], cfg_m["modality_dropout"] = 0.0, {"image": 0.0, "meteo": 0.0}
    b = real_batch(processed)
    model = MultimodalModel(cfg_m, variant, DIMS).train()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(60):
        loss = compute_loss(model(b["inputs"], b["mask"], b["lengths"]), b["y"], 1.0, 0.3)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05, f"{variant} : perte finale {loss.item():.4f}"


def test_reproducibility_same_seed(processed):
    r1 = fit(processed, "gmu", seed=7, use_mlflow=False)
    s1 = torch.load(Path(processed["paths"]["models_dir"]) / "gmu_s7.pt", weights_only=False)["state_dict"]
    r2 = fit(processed, "gmu", seed=7, use_mlflow=False)
    s2 = torch.load(Path(processed["paths"]["models_dir"]) / "gmu_s7.pt", weights_only=False)["state_dict"]
    assert [h["train_loss"] for h in r1["history"]] == [h["train_loss"] for h in r2["history"]]
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_collate_pads_sequences_and_marks_absent_modality():
    item = lambda t, img: {"inputs": {"image": img, "meteo": torch.ones(t, F)},  # noqa: E731
                           "mask": {"image": img is not None, "meteo": True}, "y": torch.tensor(1.0), "id": "x"}
    b = collate([item(30, torch.ones(10, 64, 64)), item(25, None)])
    assert b["inputs"]["meteo"].shape == (2, 30, F) and b["lengths"].tolist() == [30, 25]
    assert b["inputs"]["meteo"][1, 25:].abs().sum() == 0
    assert b["mask"]["image"].tolist() == [1.0, 0.0] and b["inputs"]["image"][1].abs().sum() == 0


def test_augmentations_preserve_label_quantities():
    rng = np.random.default_rng(0)
    img = rng.random((10, 64, 64)).astype(np.float32)
    aug = ImageAugment({"hflip": True, "vflip": True, "rot90": True}, rng)
    for _ in range(5):
        out = aug(img)
        assert np.allclose(out.mean(axis=(1, 2)), img.mean(axis=(1, 2)), atol=1e-6)   # moyennes par canal intactes
    met = rng.random((T, F)).astype(np.float32)
    out = MeteoAugment({"noise_std": 0.1, "exclude": ["PRECTOTCORR"]}, FEATS, rng)(met)
    rain = FEATS.index("PRECTOTCORR")
    assert np.array_equal(out[:, rain], met[:, rain]) and not np.allclose(out, met)   # pluie jamais bruitée
