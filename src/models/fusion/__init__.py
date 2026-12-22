"""Modules de fusion. Interface commune :
    forward(e: dict[modalité -> [B, d]]) -> (h [B, d_out], infos: dict)
L'attribut `d_out` donne la dimension de sortie ; `late = True` signale une fusion au niveau des décisions."""
from src.models.fusion.concat import ConcatFusion
from src.models.fusion.gmu import GMUFusion
from src.models.fusion.late import LateFusion
from src.models.fusion.none import NoFusion

FUSIONS = {"none": NoFusion, "concat": ConcatFusion, "gmu": GMUFusion, "late": LateFusion}


def build_fusion(name: str, modalities: list, d: int, d_h: int, params: dict = None):
    """`params` : hyperparamètres propres au module (model.fusion_params.<nom> dans params.yaml, T5)."""
    return FUSIONS[name](modalities, d, d_h, **(params or {}))
