"""T6 — Partie D.3 : scénario de dérive progressive sur la modalité image.

Flux de production simulé : `n_periods` périodes de `per_period` requêtes tirées (avec remise) de la saison la plus
récente (2024-25, jamais utilisée pour l'entraînement ni pour les seuils). À partir de `drift_start`, les images
s'assombrissent progressivement (DN x facteur : 1 - darkening_step x (k - début + 1), plancher darkening_floor),
ce qui simule une dégradation du capteur ou une brume persistante. Les étiquettes terrain arrivent avec un retard
de `label_delay` période(s) (POST /feedback). Chaque requête porte l'en-tête X-Period.

Deux modes :
  - en processus (défaut) : API créée localement (modèle chargé depuis le registre MLflow), journal dédié, puis
    évaluation de la dérive -> reports/t6/scenario/{periodes.csv, derive.png, scenario.md, scenario.json} ;
  - --url http://localhost:8000 : envoie le flux à l'API du docker compose (le service de monitoring et Grafana
    affichent la détection en direct).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import get_logger, load_config
from src.monitoring.stream import RequestFactory

log = get_logger("monitoring.scenario")


def darkening(k: int, S: dict) -> float:
    if k < S["drift_start"]:
        return 1.0
    return max(1.0 - S["darkening_step"] * (k - S["drift_start"] + 1), S["darkening_floor"])


def stream(cfg: dict, post, S: dict) -> pd.DataFrame:
    """Envoie le flux ; `post(path, **kw)` renvoie (code, json). Renvoie le journal côté client."""
    rf = RequestFactory(cfg)
    pool = rf.ids(split_csv=str(Path(cfg["paths"]["splits_dir"]) / "test.csv"))
    rng = np.random.default_rng(S["seed"])
    sent, pending = [], []
    for k in range(S["n_periods"]):
        f = darkening(k, S)
        per = f"P{k:02d}"
        for sid in rng.choice(pool, S["per_period"], replace=True):
            q = rf.build(sid, darkening=f)
            code, body = post("/predict", files=q["files"], headers={"X-Period": per})
            if code != 200:
                log.warning("Requête refusée (%s) : %s", code, body)
                continue
            sent.append({"periode": per, "facteur": f, "label": q["label"], "request_id": body["request_id"],
                         "prob": body["probability_stress"], "prediction": body["prediction"], "mode": body["mode"],
                         "latency_ms": body["latency_ms"]})
            pending.append((k, body["request_id"], q["label"]))
        ready = [p for p in pending if p[0] <= k - S["label_delay"]]
        for _, rid, y in ready:
            post("/feedback", json={"request_id": rid, "label": int(y)})
        pending = [p for p in pending if p not in ready]
        log.info("Période %s : facteur de luminosité %.2f, %d requêtes", per, f, S["per_period"])
    for _, rid, y in pending:
        post("/feedback", json={"request_id": rid, "label": int(y)})
    return pd.DataFrame(sent)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--url", default=None, help="API distante (docker compose) ; sinon API en processus")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    S, M = cfg["t6"]["scenario"], cfg["t6"]["monitoring"]
    out = Path(a.out or Path(cfg["t6"]["out_dir"]) / "scenario")
    out.mkdir(parents=True, exist_ok=True)

    if a.url:
        import requests

        def post(path, **kw):
            r = requests.post(a.url.rstrip("/") + path, timeout=30, **kw)
            return r.status_code, r.json()
        df = stream(cfg, post, S)
        df.to_csv(out / "flux_client.csv", index=False)
        log.info("Flux envoyé à %s : suivre la détection dans Grafana (tableau « Projet 7 »)", a.url)
        return

    from fastapi.testclient import TestClient

    from src.monitoring.drift import Reference, evaluate, load_log, plot
    from src.serving.api import create_app
    log_path = out / "predictions.jsonl"
    log_path.unlink(missing_ok=True)
    os.environ["PREDICTION_LOG"] = str(log_path)
    app = create_app()
    with TestClient(app) as c:
        def post(path, **kw):
            r = c.post(path, **kw)
            return r.status_code, r.json()
        df = stream(cfg, post, S)
        fetched = app.state.st.fetched
    df.to_csv(out / "flux_client.csv", index=False)

    pred, _ = load_log(log_path)
    ref = Reference(fetched.reference_path)
    per = evaluate(pred, ref, M, cfg["meteo"]["parameters"])
    fac = df.groupby("periode")["facteur"].first()
    per.insert(1, "facteur_luminosite", per["periode"].map(fac))
    per.to_csv(out / "periodes.csv", index=False)
    title = (f"Scénario : assombrissement progressif des images à partir de P{S['drift_start']:02d} "
             f"(modèle {fetched.name} v{fetched.version})")
    plot(per, M, out / "derive.png", ref.thr, title=title)
    first = {t: (per.loc[per[f"alerte_{t}"], "periode"].iloc[0] if per[f"alerte_{t}"].any() else None)
             for t in ("image", "meteo", "predictions", "manque_image", "performance")}
    lat = df["latency_ms"].to_numpy()
    res = {"modele": f"{fetched.name}:{fetched.version}", "debut_derive": f"P{S['drift_start']:02d}",
           "premiere_alerte": first, "seuils": ref.thr, "n_requetes": int(len(df)),
           "latence_ms_p50_p95": [float(np.percentile(lat, 50)), float(np.percentile(lat, 95))]}
    (out / "scenario.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = [c for c in ["periode", "facteur_luminosite", "n", "mmd2_image", "p_image", "luminosite_delta",
                        "ks_meteo_max", "psi_predictions", "taux_stress", "rappel", "precision", "auprc",
                        "alerte_image", "alerte_meteo", "alerte_predictions", "alerte_performance"] if c in per]
    md = ["# T6 — Scénario de dérive (partie D.3)", "",
          f"- Flux : {S['n_periods']} périodes × {S['per_period']} requêtes (saison 2024-25), image assombrie à partir "
          f"de P{S['drift_start']:02d} ; étiquettes reçues avec {S['label_delay']} période(s) de retard.",
          f"- Modèle servi : {res['modele']} (chargé depuis le registre MLflow).",
          f"- Première alerte : {first}", "",
          per[cols].round(4).to_markdown(index=False), ""]
    (out / "scenario.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Première alerte par type : %s", first)


if __name__ == "__main__":
    main()
