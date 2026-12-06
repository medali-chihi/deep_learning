import torch.nn as nn


class MLPHead(nn.Module):
    """Tête de classification binaire : Dropout -> Linéaire(d_in, hidden) -> ReLU -> Linéaire(hidden, 1)."""

    def __init__(self, d_in: int, hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, h):
        return self.net(h).squeeze(1)
