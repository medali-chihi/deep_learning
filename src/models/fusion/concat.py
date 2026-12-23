import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """Fusion intermédiaire naïve : h = ReLU(W [e_1 ; ... ; e_M] + b), répétée `layers` fois (T5 : profondeur)."""
    late = False

    def __init__(self, modalities: list, d: int, d_h: int, layers: int = 1):
        super().__init__()
        self.mods, self.d_out = list(modalities), d_h
        dims = [len(modalities) * d] + [d_h] * layers
        self.proj = nn.Sequential(*[m for i in range(layers) for m in (nn.Linear(dims[i], dims[i + 1]), nn.ReLU())])

    def forward(self, e: dict):
        return self.proj(torch.cat([e[m] for m in self.mods], dim=1)), {}
