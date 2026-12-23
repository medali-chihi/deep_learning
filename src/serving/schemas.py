"""Schémas Pydantic : validation des entrées (types, tailles, formats, bornes physiques) et des réponses de l'API."""
import datetime as dt
from typing import Dict, List, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

# ----------------------------------------------------------------------------------------------- entrées


class ImagePatch(BaseModel):
    """Patch Sentinel-2 L2A au format de l'ingestion (src/ingestion/sentinel2.py), fichier .npz."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    bands: np.ndarray
    scl: np.ndarray
    band_names: List[str]
    date: Optional[dt.date] = None
    expected_bands: List[str] = Field(exclude=True)
    size: int = Field(exclude=True)

    @model_validator(mode="after")
    def check(self):
        n, s = len(self.expected_bands), self.size
        if self.band_names != self.expected_bands:
            raise ValueError(f"band_names doit valoir {self.expected_bands} (reçu : {self.band_names})")
        if self.bands.shape != (n, s, s):
            raise ValueError(f"bands doit avoir la forme ({n}, {s}, {s}) (reçu : {self.bands.shape})")
        if not np.issubdtype(self.bands.dtype, np.integer):
            raise ValueError(f"bands doit contenir des entiers (DN Sentinel-2, uint16) (reçu : {self.bands.dtype})")
        if self.bands.min() < 0 or self.bands.max() > 65535:
            raise ValueError("bands hors de l'intervalle des DN Sentinel-2 [0, 65535]")
        if self.scl.shape != (s, s):
            raise ValueError(f"scl doit avoir la forme ({s}, {s}) (reçu : {self.scl.shape})")
        if not np.issubdtype(self.scl.dtype, np.integer) or self.scl.min() < 0 or self.scl.max() > 11:
            raise ValueError("scl doit contenir les classes de scène Sen2Cor (entiers 0 à 11)")
        return self


def meteo_day_model(features: List[str], bounds: Dict[str, list], fill_value: float):
    """Modèle d'une ligne météo journalière : date + variables bornées ; fill_value NASA POWER (-999) -> manquant."""
    fields = {"date": (dt.date, ...)}
    for f in features:
        lo, hi = bounds.get(f, [None, None])
        fields[f] = (Optional[float], Field(default=None, ge=lo, le=hi))

    def _fill(cls, v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or v == fill_value:
            return None
        return v
    validators = {"fill": field_validator(*features, mode="before")(_fill)}
    return create_model("MeteoDay", __validators__=validators, **fields)


class Feedback(BaseModel):
    """Étiquette observée a posteriori (terrain), pour suivre la performance réelle."""
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    label: Literal[0, 1]


# ----------------------------------------------------------------------------------------------- réponses


class PredictResponse(BaseModel):
    prediction: Literal["stress", "pas_de_stress"]
    confidence: float = Field(description="probabilité calibrée de la classe prédite")
    probability_stress: float
    threshold: float
    modalities_used: List[str]
    missing_modalities: List[str]
    mode: Literal["fusion", "image_seule", "meteo_seule"]
    warnings: List[str]
    model_version: str
    request_id: str
    latency_ms: float


class ExplainResponse(BaseModel):
    prediction: PredictResponse
    explanation: dict


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str]
    uptime_s: float
    last_error: Optional[str] = None


class ModelInfo(BaseModel):
    name: str
    version: str
    alias: str
    run_id: Optional[str]
    registered_at: Optional[str]
    trained_at: Optional[str]
    packaged_at: str
    git_commit: str
    data_version: dict
    champion: dict
    fallback: dict
    threshold_policy: dict
    modes: dict
    model_card: str
    model_card_repo: str
