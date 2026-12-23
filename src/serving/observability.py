"""Surveillance technique de l'API : métriques Prometheus + journal des prédictions (minimisé, sans donnée brute).

Journal (JSONL) : une ligne par prédiction avec uniquement ce qui sert au monitoring du modèle (mode, probabilité,
modalités manquantes, fraction nuageuse, moyennes des canaux, embedding image de 64 valeurs, moyennes météo
sur 30 jours). Ne sont JAMAIS conservés : le patch image, la série météo brute, les coordonnées ou l'identifiant
de la parcelle, l'adresse IP du client. Les lignes plus anciennes que `retention_days` sont purgées.
"""
import json
import threading
import time
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("api_requests_total", "Requêtes HTTP", ["endpoint", "method", "status"])
LATENCY = Histogram("api_request_latency_seconds", "Latence des requêtes", ["endpoint"],
                    buckets=(.005, .01, .025, .05, .075, .1, .25, .5, 1, 2.5))
PREDICTIONS = Counter("api_predictions_total", "Prédictions par classe et par mode", ["prediction", "mode"])
MISSING = Counter("api_missing_modality_total", "Modalités absentes ou rejetées", ["modality", "reason"])
PROBA = Histogram("api_prediction_probability", "Probabilité calibrée de stress",
                  buckets=tuple(i / 10 for i in range(1, 11)))
FEEDBACK = Counter("api_feedback_total", "Étiquettes reçues", ["label"])
MODEL_INFO = Gauge("api_model_info", "Modèle chargé (1)", ["name", "version"])
MODEL_LOADED_AT = Gauge("api_model_loaded_timestamp_seconds", "Horodatage du dernier chargement du modèle")
RELOADS = Counter("api_model_reloads_total", "Changements de version du modèle (promotion)")


class PredictionLog:
    def __init__(self, path, retention_days: int = 90):
        self.path = Path(path)
        self.retention_s = retention_days * 86400
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        record = {"ts": time.time(), **record}
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def purge(self) -> int:
        """Supprime les lignes au-delà de la durée de conservation ; renvoie le nombre de lignes supprimées."""
        if not self.path.exists():
            return 0
        limit = time.time() - self.retention_s
        with self.lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
            keep = [ln for ln in lines if ln and json.loads(ln).get("ts", 0) >= limit]
            self.path.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
        return len(lines) - len(keep)
