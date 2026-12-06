import torch
import torch.nn as nn


class GMUFusion(nn.Module):
    """Gated Multimodal Unit (Arevalo et al., 2017), fusion retenue en T3 :
        h_I = tanh(W_I e_I),  h_M = tanh(W_M e_M),  z = σ(W_z [e_I ; e_M] + b_z),  h = z ⊙ h_I + (1 − z) ⊙ h_M
    z (dimension d_h) mesure, par échantillon, la part de l'image dans la représentation fusionnée."""
    late = False

    def __init__(self, modalities: list, d: int, d_h: int):
        super().__init__()
        assert list(modalities) == ["image", "meteo"], "GMU implémentée pour (image, meteo)"
        self.d_out = d_h
        self.w_i = nn.Linear(d, d_h, bias=False)
        self.w_m = nn.Linear(d, d_h, bias=False)
        self.w_z = nn.Linear(2 * d, d_h)

    def forward(self, e: dict):
        e_i, e_m = e["image"], e["meteo"]
        z = torch.sigmoid(self.w_z(torch.cat([e_i, e_m], dim=1)))
        h = z * torch.tanh(self.w_i(e_i)) + (1 - z) * torch.tanh(self.w_m(e_m))
        return h, {"gate": z}
