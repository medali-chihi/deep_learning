"""Tests de la tâche 5 : options d'entraînement (lr séparés, encodeurs figés), espace de recherche Optuna,
ablations, statistiques (McNemar, ECE, bootstrap), perturbations de robustesse et explicabilité (Shapley, EMAP)."""
import copy

import numpy as np
import optuna
import pytest
import torch

from src.common import load_config
from src.data.dataset import MultimodalDataset
from src.models.multimodal import MultimodalModel
from src.t5.common import apply_overrides, ece, mcnemar, stratified_indices, wilcoxon
from src.t5.explain import emap, integrated_gradients, shapley
from src.t5.optimize import suggest
from src.t5.robustness import image_corruption, meteo_corruption, missing
from src.train import fit, make_loader, make_optimizer

BASE = load_config("configs/params.yaml")
DIMS = {"image": 10, "meteo": 9}


def batch(cfg, n=8):
    return next(iter(make_loader(MultimodalDataset(cfg, "test"), n, False, 0)))


# ----------------------------------------------------------------------------- entraînement
def test_separate_learning_rates_create_two_groups():
    model = MultimodalModel(BASE["model"], "gmu", DIMS)
    opt = make_optimizer(model, {**BASE["train"], "lr_enc": 1e-4})
    assert [g["lr"] for g in opt.param_groups] == [1e-4, BASE["train"]["lr"]]
    n_enc = sum(p.numel() for p in model.encoders.parameters())
    assert sum(p.numel() for p in opt.param_groups[0]["params"]) == n_enc
    assert len(make_optimizer(model, BASE["train"]).param_groups) == 1          # T4 inchangé


def test_frozen_pretrained_encoders_do_not_change(processed, tmp_path):
    cfg = copy.deepcopy(processed)
    cfg["train"]["epochs"] = 1
    cfg["t5"]["pretrained"] = str(tmp_path / "models" / "{variant}_s{seed}.pt")
    for v in ("image_only", "meteo_only"):
        fit(cfg, v, 3, use_mlflow=False)
    cfg["train"].update(encoder_init="pretrained", freeze_epochs=1000, epochs=2)
    r = fit(cfg, "gmu", 3, use_mlflow=False, spec={"name": "gmu_fige"})
    ref = torch.load(tmp_path / "models" / "image_only_s3.pt", weights_only=False)["state_dict"]
    got = r["model"].state_dict()
    for k, v in ref.items():
        if k.startswith("encoders.image."):
            assert torch.equal(v, got[k]), k                     # poids ET statistiques BatchNorm figés
    assert not torch.equal(r["model"].fusion.w_z.weight, MultimodalModel(cfg["model"], "gmu", DIMS).fusion.w_z.weight)


def test_fold_filters_select_seasons(processed, tmp_path):
    import pandas as pd
    sp = tmp_path / "splits"
    for split in ("train", "val"):
        d = pd.read_csv(sp / f"{split}.csv")
        d["season"] = ["A", "B"] * (len(d) // 2)
        d.to_csv(sp / f"{split}.csv", index=False)
    ds = MultimodalDataset(processed, ["train", "val"], filters={"season": ["A"]})
    assert len(ds) == 16 and set(ds.items.season) == {"A"}


# ----------------------------------------------------------------------------- Optuna et ablations
def test_search_space_respects_variants_and_conditions():
    space = BASE["t5"]["hpo"]["space"]
    for v in ("image_only", "gmu", "concat"):
        trial = optuna.trial.FixedTrial({k: (sp["choices"][-1] if sp["type"] == "categorical" else sp["low"])
                                         for k, sp in space.items()})
        got = suggest(trial, space, v)
        assert ("model.fusion_params.gmu.gate" in got) == (v == "gmu")
        assert ("train.encoder_init" in got) == (v != "image_only")
        if got.get("train.encoder_init") == "pretrained":
            assert "train.freeze_epochs" in got
    trial = optuna.trial.FixedTrial({"train.encoder_init": "scratch", **{k: sp["low"] for k, sp in space.items()
                                                                        if sp["type"] != "categorical"},
                                     **{k: sp["choices"][0] for k, sp in space.items() if sp["type"] == "categorical"
                                        and k != "train.encoder_init"}})
    assert "train.freeze_epochs" not in suggest(trial, space, "gmu")


def test_ablation_overrides():
    c, v = apply_overrides(BASE, "gmu", {"variant": "meteo_only"})
    assert v == "meteo_only"
    c, v = apply_overrides(BASE, "gmu", {"fusion": "concat"})
    assert c["model"]["variants"]["gmu"]["fusion"] == "concat" and BASE["model"]["variants"]["gmu"]["fusion"] == "gmu"
    c, _ = apply_overrides(BASE, "gmu", {"model.fusion_params.gmu.gate": "flip"})
    assert c["model"]["fusion_params"]["gmu"]["gate"] == "scalar"
    c, _ = apply_overrides(BASE, "gmu", {"model.aux_loss_weight": 0.0})
    assert c["model"]["aux_loss_weight"] == 0.0


# ----------------------------------------------------------------------------- statistiques
def test_mcnemar_and_wilcoxon():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    assert mcnemar(y, y, y)["p_value"] == 1.0
    r = mcnemar(y, y, 1 - y)                                      # A juste partout, B faux partout
    assert r["b_A_juste_B_faux"] == 8 and r["c_A_faux_B_juste"] == 0 and r["p_value"] < 0.01
    assert wilcoxon([1, 2, 3], [1, 2, 3])["p_value"] == 1.0


def test_ece_and_stratified_bootstrap():
    y = np.array([0, 0, 1, 1])
    assert ece(y, y.astype(float)) == 0.0
    assert ece(y, np.full(4, 0.5)) == pytest.approx(0.0)
    assert ece(y, np.array([1.0, 1.0, 0.0, 0.0])) == pytest.approx(1.0)
    for idx in stratified_indices(np.array([0] * 10 + [1] * 3), 20):
        assert len(idx) == 13 and (idx >= 10).sum() == 3


# ----------------------------------------------------------------------------- robustesse
def test_perturbations_shapes_and_effects(processed):
    b = batch(processed)
    rng = np.random.default_rng(0)
    ref = b["inputs"]["image"].clone()
    out = image_corruption("occlusion", 0.25, rng)(b)
    assert out["inputs"]["image"].shape == ref.shape and torch.equal(b["inputs"]["image"], ref)   # pas d'effet de bord
    assert (out["inputs"]["image"][:, -1] == 0).float().mean() == pytest.approx(0.25, abs=0.01)  # masque « nuage »
    blur = image_corruption("blur", 2.0, rng)(b)["inputs"]["image"]
    assert torch.equal(blur[:, -1], ref[:, -1]) and blur[:, :-1].std() < ref[:, :-1].std()
    tr = meteo_corruption("truncation", 5, rng)(b)
    assert (tr["lengths"] == 25).all() and tr["inputs"]["meteo"][:, 25:].abs().sum() == 0
    m = missing("image", 1.0, rng)(b)
    assert m["mask"]["image"].sum() == 0 and b["mask"]["image"].sum() == len(b["y"])


# ----------------------------------------------------------------------------- explicabilité
def test_shapley_efficiency_and_emap_on_additive_function(processed):
    torch.manual_seed(0)
    model = MultimodalModel(BASE["model"], "gmu", DIMS).eval()
    b = batch(processed)
    sh = shapley(model, b)
    np.testing.assert_allclose(sh.phi_image + sh.phi_meteo, sh.f_full - sh.f_vide, atol=1e-5)   # efficacité
    a, c = np.random.default_rng(0).normal(size=(2, 6))
    F_add = a[:, None] + c[None, :]
    np.testing.assert_allclose(emap(F_add), np.diag(F_add), atol=1e-12)       # une fonction additive est sa projection


def test_integrated_gradients_completeness(processed):
    torch.manual_seed(0)
    model = MultimodalModel(BASE["model"], "gmu", DIMS).eval()
    b = batch(processed, 2)
    ig = integrated_gradients(model, b, "meteo", steps=64)
    with torch.no_grad():
        full = model(b["inputs"], b["mask"], b["lengths"])["logit"]
        base = model({**b["inputs"], "meteo": torch.zeros_like(b["inputs"]["meteo"])}, b["mask"], b["lengths"])["logit"]
    np.testing.assert_allclose(ig.reshape(2, -1).sum(1), (full - base).numpy(), atol=0.05)  # complétude (≈)
