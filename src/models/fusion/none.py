import torch.nn as nn


class NoFusion(nn.Module):
    """Baseline unimodale : la représentation de l'unique modalité passe telle quelle à la tête."""
    late = False

    def __init__(self, modalities: list, d: int, d_h: int):
        super().__init__()
        assert len(modalities) == 1, "NoFusion attend une seule modalité"
        self.m, self.d_out = modalities[0], d

    def forward(self, e: dict):
        return e[self.m], {}
