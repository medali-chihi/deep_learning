"""Génère le tableau de bord Grafana du projet (monitoring/grafana/dashboards/projet7.json).

Usage : python tools/make_dashboard.py
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
panels, pid = [], [0]


def _id():
    pid[0] += 1
    return pid[0]


def row(title, y):
    panels.append({"type": "row", "title": title, "id": _id(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}})


def ts(title, targets, x, y, w=8, h=8, unit=None, desc="", thresholds=None, minv=None, maxv=None):
    fc = {"defaults": {"custom": {"lineWidth": 2, "pointSize": 4, "showPoints": "auto", "spanNulls": True}},
          "overrides": []}
    if unit:
        fc["defaults"]["unit"] = unit
    if minv is not None:
        fc["defaults"]["min"] = minv
    if maxv is not None:
        fc["defaults"]["max"] = maxv
    for name, color in (thresholds or []):                       # séries de seuil : pointillés
        fc["overrides"].append({"matcher": {"id": "byName", "options": name},
                                "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [8, 6]}},
                                               {"id": "color", "value": {"mode": "fixed", "fixedColor": color}}]})
    panels.append({"type": "timeseries", "title": title, "id": _id(), "datasource": DS, "description": desc,
                   "gridPos": {"h": h, "w": w, "x": x, "y": y}, "fieldConfig": fc,
                   "options": {"legend": {"displayMode": "list", "placement": "bottom"}},
                   "targets": [{"datasource": DS, "expr": e, "legendFormat": lf, "refId": chr(65 + i)}
                               for i, (e, lf) in enumerate(targets)]})


def stat(title, expr, legend, x, y, w=8, h=4, mappings=None, desc=""):
    p = {"type": "stat", "title": title, "id": _id(), "datasource": DS, "description": desc,
         "gridPos": {"h": h, "w": w, "x": x, "y": y},
         "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "textMode": "value_and_name", "colorMode": "background"},
         "fieldConfig": {"defaults": {"mappings": mappings or [],
                                      "thresholds": {"mode": "absolute", "steps": [{"color": "green", "value": None},
                                                                                   {"color": "red", "value": 1}]}},
                         "overrides": []},
         "targets": [{"datasource": DS, "expr": expr, "legendFormat": legend, "refId": "A", "instant": True}]}
    panels.append(p)


ALERT_MAP = [{"type": "value", "options": {"0": {"text": "OK", "color": "green"}, "1": {"text": "ALERTE", "color": "red"}}}]

row("Service : API d'inférence", 0)
stat("Modèle chargé (registre MLflow)", "api_model_info", "{{name}} v{{version}}", 0, 1, w=8,
     mappings=[{"type": "value", "options": {"1": {"text": "chargé", "color": "green"}}}])
stat("Requêtes servies (total)", 'sum(api_requests_total{endpoint="/predict"})', "/predict", 8, 1, w=8)
stat("Version surveillée / période", "projet7_monitor_period_index", "index de période", 16, 1, w=8)
ts("Requêtes par seconde", [('sum by (endpoint) (rate(api_requests_total[1m]))', "{{endpoint}}")], 0, 5, unit="reqps")
ts("Taux d'erreur", [('sum(rate(api_requests_total{status=~"5.."}[1m])) / clamp_min(sum(rate(api_requests_total[1m])), 1e-9)', "5xx"),
                      ('sum(rate(api_requests_total{status=~"4.."}[1m])) / clamp_min(sum(rate(api_requests_total[1m])), 1e-9)', "4xx (entrées invalides)")],
   8, 5, unit="percentunit", minv=0, maxv=1)
ts("Latence de /predict", [('histogram_quantile(0.5, sum by (le) (rate(api_request_latency_seconds_bucket{endpoint="/predict"}[1m])))', "p50"),
                           ('histogram_quantile(0.95, sum by (le) (rate(api_request_latency_seconds_bucket{endpoint="/predict"}[1m])))', "p95")],
   16, 5, unit="s")
ts("CPU", [('rate(process_cpu_seconds_total{job=~"api|monitor"}[1m])', "{{job}}")], 0, 13, unit="percentunit")
ts("Mémoire résidente", [('process_resident_memory_bytes{job=~"api|monitor"}', "{{job}}")], 8, 13, unit="bytes")
ts("Prédictions par mode et par classe", [('sum by (mode, prediction) (rate(api_predictions_total[1m]))', "{{mode}} / {{prediction}}")],
   16, 13, unit="reqps")

row("Modèle : dérive et performance (service de monitoring, période par période)", 21)
for i, t in enumerate(("image", "meteo", "predictions", "manque_image", "performance")):
    # 5 cases sur 24 colonnes sans chevauchement (Grafana décale vers le bas une case qui en chevauche une autre)
    stat(f"Alerte {t.replace('_', ' ')}", f'projet7_drift_alert{{type="{t}"}}', t, 5 * i, 22,
         w=5 if i < 4 else 4, mappings=ALERT_MAP)
ts("Image : MMD² des embeddings", [("projet7_drift_image_mmd2", "MMD²"),
                                    ('projet7_drift_threshold{statistic="mmd2_image"}', "seuil")],
   0, 26, thresholds=[("seuil", "red")], desc="Seuil : quantile 99 % sur des périodes de la saison de validation")
ts("Image : écart de luminosité", [("projet7_drift_image_brightness_delta", "écart"),
                                   ('projet7_drift_threshold{statistic="luminosite_bas"}', "borne basse"),
                                   ('projet7_drift_threshold{statistic="luminosite_haut"}', "borne haute")],
   8, 26, thresholds=[("borne basse", "red"), ("borne haute", "red")])
ts("Météo : statistique KS maximale", [("projet7_drift_meteo_ks_max", "KS max"),
                                       ('projet7_drift_threshold{statistic="ks_meteo_max"}', "seuil")],
   16, 26, thresholds=[("seuil", "red")])
ts("Prédictions : PSI et taux de stress", [("projet7_drift_prediction_psi", "PSI"),
                                          ('projet7_drift_threshold{statistic="psi_predictions"}', "seuil PSI"),
                                          ("projet7_prediction_stress_rate", "taux de stress prédit")],
   0, 34, thresholds=[("seuil PSI", "red")])
ts("Modalités manquantes ou rejetées", [("projet7_missing_rate", "{{modality}}")], 8, 34, unit="percentunit",
   minv=0, maxv=1)
ts("Performance réelle (étiquettes reçues)", [("projet7_performance", "{{metric}}")], 16, 34, minv=0, maxv=1)

dash = {"title": "Projet 7 — stress hydrique : service et modèle", "uid": "projet7", "schemaVersion": 39,
        "version": 1, "editable": True, "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
        "tags": ["projet7", "mlops"], "panels": panels, "templating": {"list": []}, "annotations": {"list": []}}
out = Path("monitoring/grafana/dashboards/projet7.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dash, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"{len(panels)} panneaux -> {out}")
