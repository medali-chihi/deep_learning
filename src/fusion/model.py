"""Modèle multimodal image (Sentinel-2) + série météo/sol pour le stress hydrique.

Architecture (Tâche 3, partie B) :
  E_I : CNN 3 blocs      image [B, C_img, 64, 64] -> e_I [B, d]
  E_M : GRU 1 couche     météo [B, T, F]          -> e_M [B, d]
  F   : fusion           'gmu' (retenue) | 'concat' (baseline) | 'film' (ablation : la météo module l'image)
  H   : MLP              h [B, d_h] -> logit [B]
  + têtes auxiliaires unimodales (logits image et météo) pour la perte auxiliaire.
Une image absente (nuages) est remplacée par un jeton appris ; le modality dropout simule ce cas à l'entraînement.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class ImageEncoder(nn.Module):
    """[B, C, 64, 64] -> 32×32 -> 16×16 -> carte [B, 128, 16, 16] -> (FiLM optionnelle) -> GAP -> [B, d]."""

    def __init__(self, c_in: int, d: int, width: int = 32):
        super().__init__()
        self.b1 = conv_block(c_in, width)
        self.b2 = conv_block(width, 2 * width)
        self.b3 = conv_block(2 * width, 4 * width)
        self.n_maps = 4 * width
        self.proj = nn.Linear(self.n_maps, d)

    def forward(self, x, gamma=None, beta=None):
        x = F.max_pool2d(self.b1(x), 2)
        x = F.max_pool2d(self.b2(x), 2)
        x = self.b3(x)                                            # [B, 128, 16, 16]
        if gamma is not None:                                     # FiLM : γ ⊙ F + β, par canal
            x = gamma[:, :, None, None] * x + beta[:, :, None, None]
        return self.proj(x.mean(dim=(2, 3)))                      # global average pooling


class MeteoEncoder(nn.Module):
    """[B, T, F] -> GRU -> dernier état caché [B, hidden] -> [B, d]."""

    def __init__(self, n_feat: int, d: int, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, d)

    def forward(self, x):
        _, h = self.gru(x)
        return self.proj(h[-1])


class GMU(nn.Module):
    """Gated Multimodal Unit (Arevalo et al., 2017).
    h_I = tanh(W_I e_I), h_M = tanh(W_M e_M), z = σ(W_z [e_I ; e_M]), h = z ⊙ h_I + (1 − z) ⊙ h_M."""

    def __init__(self, d: int, d_h: int):
        super().__init__()
        self.w_i, self.w_m = nn.Linear(d, d_h, bias=False), nn.Linear(d, d_h, bias=False)
        self.w_z = nn.Linear(2 * d, d_h)

    def forward(self, e_i, e_m):
        z = torch.sigmoid(self.w_z(torch.cat([e_i, e_m], dim=1)))
        return z * torch.tanh(self.w_i(e_i)) + (1 - z) * torch.tanh(self.w_m(e_m)), z


class StressFusionNet(nn.Module):
    def __init__(self, c_img: int, n_feat: int, fusion: str = "gmu", d: int = 64, d_h: int = 64,
                 p_drop_image: float = 0.2, p_drop_meteo: float = 0.1, dropout: float = 0.3):
        super().__init__()
        assert fusion in {"gmu", "concat", "film"}
        self.fusion, self.p_img, self.p_met = fusion, p_drop_image, p_drop_meteo
        self.enc_i, self.enc_m = ImageEncoder(c_img, d), MeteoEncoder(n_feat, d)
        self.missing_img = nn.Parameter(torch.zeros(d))          # jeton appris « image absente »
        self.missing_met = nn.Parameter(torch.zeros(d))          # jeton appris « météo absente »
        if fusion == "gmu":
            self.fuse = GMU(d, d_h)
        elif fusion == "concat":
            self.fuse = nn.Sequential(nn.Linear(2 * d, d_h), nn.ReLU())
        else:                                                     # film : météo -> (γ, β) sur les 128 cartes
            self.film = nn.Linear(d, 2 * self.enc_i.n_maps)
            self.fuse = nn.Sequential(nn.Linear(2 * d, d_h), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_h, 32), nn.ReLU(), nn.Linear(32, 1))
        self.aux_i, self.aux_m = nn.Linear(d, 1), nn.Linear(d, 1)

    def forward(self, image, meteo, image_present=None):
        B = image.shape[0]
        img_on = torch.ones(B, device=image.device) if image_present is None else image_present.float()
        met_on = torch.ones(B, device=image.device)
        if self.training:                                         # modality dropout (jamais les deux à la fois)
            drop_i = torch.rand(B, device=image.device) < self.p_img
            drop_m = (torch.rand(B, device=image.device) < self.p_met) & ~drop_i
            img_on, met_on = img_on * (~drop_i).float(), met_on * (~drop_m).float()

        e_m = self.enc_m(meteo)
        e_m = met_on[:, None] * e_m + (1 - met_on[:, None]) * self.missing_met
        if self.fusion == "film":
            gamma, beta = self.film(e_m).chunk(2, dim=1)
            e_i = self.enc_i(image, 1 + gamma, beta)              # γ centré sur 1 : identité à l'initialisation
        else:
            e_i = self.enc_i(image)
        e_i = img_on[:, None] * e_i + (1 - img_on[:, None]) * self.missing_img

        if self.fusion == "gmu":
            h, z = self.fuse(e_i, e_m)
        else:
            h, z = self.fuse(torch.cat([e_i, e_m], dim=1)), None
        return {"logit": self.head(h).squeeze(1), "logit_img": self.aux_i(e_i).squeeze(1),
                "logit_met": self.aux_m(e_m).squeeze(1), "gate": z}


def fusion_loss(out: dict, y: torch.Tensor, pos_weight: float, lam: float = 0.3) -> torch.Tensor:
    """L = BCE_pondérée(ŷ, y) + λ · ½ [BCE(ŷ_I, y) + BCE(ŷ_M, y)]   (pos_weight = N_neg / N_pos du train)."""
    pw = torch.tensor(pos_weight, device=y.device)
    bce = lambda logit: F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)  # noqa: E731
    return bce(out["logit"]) + lam * 0.5 * (bce(out["logit_img"]) + bce(out["logit_met"]))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
