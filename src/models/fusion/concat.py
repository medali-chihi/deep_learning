import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """Fusion intermédiaire naïve : h = ReLU(W [e_1 ; ... ; e_M] + b)."""
    late = False

    def __init__(self, modalities: list, d: int, d_h: int):
        super().__init__()
        self.mods, self.d_out = list(modalities), d_h
        self.proj = nn.Sequential(nn.Linear(len(modalities) * d, d_h), nn.ReLU())

    def forward(self, e: dict):
        return self.proj(torch.cat([e[m] for m in self.mods], dim=1)), {}
