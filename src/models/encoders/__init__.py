"""Encodeurs par modalité : chacun renvoie une représentation [B, d]."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class CNNImageEncoder(nn.Module):
    """[B, C, 64, 64] -> 3 blocs conv (width, 2w, 4w), max-pool après les 2 premiers -> GAP -> linéaire -> [B, d]."""

    def __init__(self, c_in: int, d: int, width: int = 32):
        super().__init__()
        self.b1 = conv_block(c_in, width)
        self.b2 = conv_block(width, 2 * width)
        self.b3 = conv_block(2 * width, 4 * width)
        self.proj = nn.Linear(4 * width, d)

    def forward(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        x = F.max_pool2d(self.b1(x), 2)
        x = F.max_pool2d(self.b2(x), 2)
        return self.proj(self.b3(x).mean(dim=(2, 3)))


class GRUMeteoEncoder(nn.Module):
    """[B, T, F] -> GRU -> état au dernier pas VALIDE (séquences complétées par des zéros) -> linéaire -> [B, d]."""

    def __init__(self, n_feat: int, d: int, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        out, _ = self.gru(x)                                      # [B, T, hidden]
        idx = (lengths - 1) if lengths is not None else torch.full((x.shape[0],), x.shape[1] - 1)
        return self.proj(out[torch.arange(x.shape[0]), idx.to(x.device)])


ENCODERS = {"cnn": CNNImageEncoder, "gru": GRUMeteoEncoder}


def build_encoder(modality: str, cfg: dict, in_dim: int, d: int) -> nn.Module:
    c = dict(cfg)
    name = c.pop("name")
    return ENCODERS[name](in_dim, d, **c)
