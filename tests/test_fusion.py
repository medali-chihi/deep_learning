"""Tests du module de fusion (dimensions, porte, modalité absente, gradient) sur un batch synthétique."""
import pytest
import torch

from src.fusion.model import GMU, StressFusionNet, fusion_loss

B, C, T, F = 6, 10, 30, 9


@pytest.fixture
def batch():
    torch.manual_seed(0)
    return torch.randn(B, C, 64, 64), torch.randn(B, T, F), torch.tensor([1, 0, 1, 0, 0, 1], dtype=torch.float32)


@pytest.mark.parametrize("fusion", ["gmu", "concat", "film"])
def test_forward_shapes(batch, fusion):
    img, met, y = batch
    out = StressFusionNet(C, F, fusion=fusion).eval()(img, met)
    assert out["logit"].shape == out["logit_img"].shape == out["logit_met"].shape == (B,)
    assert (out["gate"] is not None) == (fusion == "gmu")


def test_gmu_gate_is_a_convex_weight():
    h, z = GMU(d=16, d_h=8)(torch.randn(4, 16), torch.randn(4, 16))
    assert h.shape == z.shape == (4, 8)
    assert torch.all((z > 0) & (z < 1))
    assert torch.all(h.abs() <= 1)                    # combinaison convexe de deux tanh


def test_missing_image_uses_learned_token(batch):
    img, met, _ = batch
    model = StressFusionNet(C, F).eval()
    absent = torch.zeros(B)
    out1 = model(img, met, image_present=absent)
    out2 = model(torch.randn_like(img), met, image_present=absent)
    assert torch.allclose(out1["logit"], out2["logit"])   # l'image absente n'influence plus la sortie


def test_one_training_step_updates_all_branches(batch):
    img, met, y = batch
    model = StressFusionNet(C, F, p_drop_image=0.0, p_drop_meteo=0.0).train()
    loss = fusion_loss(model(img, met), y, pos_weight=2.0)
    loss.backward()
    for name in ("enc_i.b1.0.weight", "enc_m.gru.weight_ih_l0", "fuse.w_z.weight", "head.1.weight"):
        assert dict(model.named_parameters())[name].grad.abs().sum() > 0, name
