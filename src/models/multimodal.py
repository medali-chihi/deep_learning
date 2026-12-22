"""Assemble encodeurs + fusion + tête à partir de la configuration (params.yaml > model).

Changer d'encodeur ou de fusion = changer la config (model.encoders, model.variants), pas le code.
Modalités manquantes : le masque de présence remplace la représentation absente par un jeton appris ;
le modality dropout simule cette absence à l'entraînement (fusions intermédiaires).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoders import build_encoder
from src.models.fusion import build_fusion
from src.models.heads import MLPHead


class MultimodalModel(nn.Module):
    def __init__(self, cfg_model: dict, variant: str, in_dims: dict):
        super().__init__()
        v = cfg_model["variants"][variant]
        self.variant, self.mods, d = variant, list(v["modalities"]), cfg_model["d"]
        self.encoders = nn.ModuleDict({m: build_encoder(m, cfg_model["encoders"][m], in_dims[m], d) for m in self.mods})
        self.missing = nn.ParameterDict({m: nn.Parameter(torch.zeros(d)) for m in self.mods})   # jetons appris
        self.fusion = build_fusion(v["fusion"], self.mods, d, cfg_model["d_h"],
                                   cfg_model.get("fusion_params", {}).get(v["fusion"]))
        hc = cfg_model["head"]
        if self.fusion.late:
            self.heads = nn.ModuleDict({m: MLPHead(d, hc["hidden"], hc["dropout"]) for m in self.mods})
        else:
            self.head = MLPHead(self.fusion.d_out, hc["hidden"], hc["dropout"])
        self.use_aux = (not self.fusion.late) and len(self.mods) > 1 and cfg_model.get("aux_loss_weight", 0) > 0
        if self.use_aux:
            self.aux = nn.ModuleDict({m: nn.Linear(d, 1) for m in self.mods})
        multi = len(self.mods) > 1 and not self.fusion.late
        self.p_drop = {m: cfg_model.get("modality_dropout", {}).get(m, 0.0) if multi else 0.0 for m in self.mods}

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, inputs: dict, mask: dict, lengths=None) -> dict:
        B = next(inputs[m] for m in self.mods if inputs.get(m) is not None).shape[0]
        dev = next(self.parameters()).device
        on = {m: (mask[m].float().to(dev) if inputs.get(m) is not None else torch.zeros(B, device=dev))
              for m in self.mods}
        if self.training and len(self.mods) > 1:                  # modality dropout : au plus une modalité retirée
            none_dropped = torch.ones(B, dtype=torch.bool, device=dev)
            for m in self.mods:
                drop = (torch.rand(B, device=dev) < self.p_drop[m]) & none_dropped
                on[m] = on[m] * (~drop).float()
                none_dropped = none_dropped & ~drop
        e = {}
        for m in self.mods:
            x = inputs.get(m)
            z = self.encoders[m](x, lengths if m == "meteo" else None) if x is not None \
                else torch.zeros(B, self.missing[m].shape[0], device=dev)
            e[m] = on[m][:, None] * z + (1 - on[m][:, None]) * self.missing[m]

        if self.fusion.late:                                      # moyenne des probabilités des modalités présentes
            logits = {m: self.heads[m](e[m]) for m in self.mods}
            w = torch.stack([on[m] for m in self.mods], 1)
            w = torch.where(w.sum(1, keepdim=True) > 0, w, torch.ones_like(w))
            p = (torch.stack([torch.sigmoid(logits[m]) for m in self.mods], 1) * w).sum(1) / w.sum(1)
            p = p.clamp(1e-6, 1 - 1e-6)
            return {"logit": torch.log(p / (1 - p)), "logits_mod": logits, "gate": None, "late": True}

        h, info = self.fusion(e)
        out = {"logit": self.head(h), "gate": info.get("gate"), "late": False}
        out["logits_mod"] = {m: self.aux[m](e[m]).squeeze(1) for m in self.mods} if self.use_aux else {}
        return out


def compute_loss(out: dict, y: torch.Tensor, pos_weight: float, aux_weight: float) -> torch.Tensor:
    """Fusion intermédiaire / unimodal : BCE pondérée + λ · moyenne des BCE auxiliaires unimodales.
    Fusion tardive : moyenne des BCE de chaque tête (branches indépendantes)."""
    pw = torch.tensor(pos_weight, device=y.device)

    def bce(logit):
        return F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)

    mods = out["logits_mod"]
    if out["late"]:
        return sum(bce(v) for v in mods.values()) / len(mods)
    loss = bce(out["logit"])
    if mods:
        loss = loss + aux_weight * sum(bce(v) for v in mods.values()) / len(mods)
    return loss
