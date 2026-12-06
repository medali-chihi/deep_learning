import torch.nn as nn


class LateFusion(nn.Module):
    """Fusion tardive : une tête par modalité ; la prédiction finale est la MOYENNE des probabilités des
    modalités présentes (calculée dans MultimodalModel). Les branches n'ont aucun paramètre commun : les
    entraîner ensemble avec la somme de leurs pertes revient à les entraîner séparément."""
    late = True

    def __init__(self, modalities: list, d: int, d_h: int):
        super().__init__()
        self.mods, self.d_out = list(modalities), d

    def forward(self, e: dict):
        return None, {}
