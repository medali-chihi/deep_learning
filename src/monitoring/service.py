"""Service de monitoring du modèle (conteneur `monitor` du docker compose).

Toutes les `interval_s` secondes : lit le journal des prédictions de l'API (volume partagé), garde les lignes du
modèle actuellement « champion », évalue la dérive période par période contre la référence de CETTE version
(téléchargée du registre MLflow), publie les résultats en métriques Prometheus (port 8001) et écrit un rapport
(latest.json, periodes.csv, derive.png) dans REPORT_DIR.

Variables : MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_ALIAS, PREDICTION_LOG, REPORT_DIR, MONITOR_PORT, CONFIG_PATH.
Usage     : python -m src.monitoring.service
"""
import json
import os
import time
from pathlib import Path

from prometheus_client import Gauge, start_http_server

from src.common import get_logger, load_config
from src.monitoring.drift import Reference, evaluate, load_log, plot
from src.serving.registry import fetch, resolve, tracking_uri

log = get_logger("monitoring.service")

G = {
    "periode": Gauge("projet7_monitor_period_index", "Index de la dernière période évaluée"),
    "n": Gauge("projet7_monitor_period_requests", "Prédictions dans la dernière période"),
    "mmd2": Gauge("projet7_drift_image_mmd2", "MMD² des embeddings image (dernière période)"),
    "p_image": Gauge("projet7_drift_image_pvalue", "p-valeur MMD par permutation"),
    "lum": Gauge("projet7_drift_image_brightness_delta", "Écart de luminosité des images"),
    "ks": Gauge("projet7_drift_meteo_ks_max", "Statistique KS maximale sur les variables météo"),
    "psi": Gauge("projet7_drift_prediction_psi", "PSI des probabilités prédites"),
    "stress": Gauge("projet7_prediction_stress_rate", "Taux de stress prédit"),
    "miss": Gauge("projet7_missing_rate", "Taux de modalité absente ou rejetée", ["modality"]),
    "perf": Gauge("projet7_performance", "Performance réelle sur les étiquettes reçues", ["metric"]),
    "alert": Gauge("projet7_drift_alert", "Alerte active (1) par type", ["type"]),
    "thr": Gauge("projet7_drift_threshold", "Seuils calibrés", ["statistic"]),
    "run": Gauge("projet7_monitor_last_run_timestamp_seconds", "Dernier calcul du monitoring"),
    "version": Gauge("projet7_monitor_model_version", "Version du modèle surveillée"),
}
ALERTS = ("image", "meteo", "predictions", "manque_image", "performance")


def publish(row: dict, idx: int, thr: dict, version: str) -> None:
    def setg(g, key):
        v = row.get(key)
        if v is not None and v == v:
            g.set(float(v))
    G["periode"].set(idx)
    G["version"].set(float(version))
    for g, k in (("n", "n"), ("mmd2", "mmd2_image"), ("p_image", "p_image"), ("lum", "luminosite_delta"),
                 ("ks", "ks_meteo_max"), ("psi", "psi_predictions"), ("stress", "taux_stress")):
        setg(G[g], k)
    G["miss"].labels("image").set(row.get("manque_image", 0))
    G["miss"].labels("meteo").set(row.get("manque_meteo", 0))
    for m in ("rappel", "precision", "auprc"):
        if row.get(m) == row.get(m) and row.get(m) is not None:
            G["perf"].labels(m).set(row[m])
    for t in ALERTS:
        G["alert"].labels(t).set(float(bool(row.get(f"alerte_{t}", False))))
    for k in ("mmd2_image", "luminosite_bas", "luminosite_haut", "ks_meteo_max", "psi_predictions"):
        if k in thr:
            G["thr"].labels(k).set(thr[k])


def main() -> None:
    cfg = load_config(os.environ.get("CONFIG_PATH", "configs/params.yaml"))
    T6, M = cfg["t6"], cfg["t6"]["monitoring"]
    uri = tracking_uri(cfg)
    name = os.environ.get("MODEL_NAME", T6["registry_name"])
    alias = os.environ.get("MODEL_ALIAS", T6["alias"])
    log_path = Path(os.environ.get("PREDICTION_LOG", T6["api"]["log_path"]))
    out = Path(os.environ.get("REPORT_DIR", Path(T6["out_dir"]) / "monitoring"))
    cache = Path(os.environ.get("MODEL_CACHE_DIR", ".cache/monitor"))
    out.mkdir(parents=True, exist_ok=True)
    start_http_server(int(os.environ.get("MONITOR_PORT", 8001)))
    log.info("Monitoring : journal %s, registre %s, rapports %s", log_path, uri, out)
    refs, last_size = {}, -1
    while True:
        try:
            mv = resolve(name, alias, uri)
            version = str(mv.version)
            if version not in refs:
                refs[version] = Reference(fetch(name, alias, uri, cache).reference_path)
                log.info("Référence de la version %s chargée (seuils : %s)", version, refs[version].thr)
            ref = refs[version]
            size = log_path.stat().st_size if log_path.exists() else 0
            if size != last_size and size > 0:
                last_size = size
                pred, _ = load_log(log_path)
                pred = pred[pred["model_version"] == f"{name}:{version}"]
                per = evaluate(pred, ref, M, cfg["meteo"]["parameters"]) if len(pred) else None
                if per is not None and len(per):
                    publish(per.iloc[-1].to_dict(), len(per) - 1, ref.thr, version)
                    per.to_csv(out / "periodes.csv", index=False)
                    plot(per, M, out / "derive.png", ref.thr, title=f"Monitoring — {name} v{version}")
                    latest = {k: (v.item() if hasattr(v, "item") else v) for k, v in per.iloc[-1].to_dict().items()}
                    (out / "latest.json").write_text(json.dumps({"version": version, "derniere_periode": latest,
                                                                 "seuils": ref.thr}, indent=2, default=str,
                                                                ensure_ascii=False), encoding="utf-8")
            G["run"].set(time.time())
        except Exception as e:  # noqa: BLE001 - registre ou journal indisponible : on réessaie
            log.warning("Cycle de monitoring en échec : %s", e)
        time.sleep(M["interval_s"])


if __name__ == "__main__":
    main()
