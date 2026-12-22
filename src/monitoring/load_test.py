"""T6 — Partie B : mesure des performances sous charge légère (latence p50 / p95, débit).

Sans --url : démarre l'API (uvicorn, 1 processus) sur un port libre, modèle chargé depuis le registre MLflow,
puis l'arrête. Avec --url : vise une API déjà lancée (docker compose).
Charge : `concurrency` clients simultanés, `n_requests` requêtes /predict (image + météo, saison 2024-25).

Sorties : reports/t6/load/{load.json, load.md}
Usage   : python -m src.monitoring.load_test [--url http://localhost:8000] [--n 300] [--concurrency 1 4 8]
"""
import argparse
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from src.common import get_logger, load_config
from src.monitoring.stream import RequestFactory
from src.t5.common import write_json

log = get_logger("monitoring.load_test")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(url: str, timeout: float = 120) -> None:
    t = time.time()
    while time.time() - t < timeout:
        try:
            if requests.get(url + "/health", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"API non prête après {timeout} s : {url}")


def run_load(url: str, payloads: list, n: int, conc: int) -> dict:
    def one(i):
        q = payloads[i % len(payloads)]
        t = time.perf_counter()
        r = requests.post(url + "/predict", files=q["files"], timeout=30)
        return (time.perf_counter() - t) * 1000, r.status_code, r.json().get("latency_ms", np.nan)
    for i in range(10):                                         # échauffement
        one(i)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(one, range(n)))
    dur = time.perf_counter() - t0
    lat = np.array([r[0] for r in res])
    srv = np.array([r[2] for r in res], dtype=float)
    return {"concurrence": conc, "requetes": n, "erreurs": int(sum(r[1] != 200 for r in res)),
            "debit_req_s": round(n / dur, 1),
            "latence_client_ms": {"p50": round(float(np.percentile(lat, 50)), 1),
                                  "p95": round(float(np.percentile(lat, 95)), 1),
                                  "max": round(float(lat.max()), 1)},
            "latence_serveur_ms": {"p50": round(float(np.nanpercentile(srv, 50)), 1),
                                   "p95": round(float(np.nanpercentile(srv, 95)), 1)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--url", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out or Path(cfg["t6"]["out_dir"]) / "load")
    out.mkdir(parents=True, exist_ok=True)
    rf = RequestFactory(cfg)
    ids = rf.ids(split_csv=str(Path(cfg["paths"]["splits_dir"]) / "test.csv"))[:40]
    payloads = [rf.build(i) for i in ids]

    proc, url = None, a.url
    if url is None:
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        env = {**os.environ, "PREDICTION_LOG": str(out / "predictions_charge.jsonl")}
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.api:app", "--port", str(port),
                                 "--log-level", "warning"], env=env)
    try:
        wait_ready(url.rstrip("/"))
        results = [run_load(url.rstrip("/"), payloads, a.n, c) for c in a.concurrency]
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=30)
    for r in results:
        log.info("%s", r)
    write_json(out / "load.json", {"url": "local (uvicorn, 1 processus)" if a.url is None else a.url,
                                   "resultats": results})
    rows = ["| Clients simultanés | Requêtes | Erreurs | Débit (req/s) | Latence client p50 / p95 (ms) | "
            "Latence serveur p50 / p95 (ms) |", "|---|---|---|---|---|---|"]
    for r in results:
        rows.append(f"| {r['concurrence']} | {r['requetes']} | {r['erreurs']} | {r['debit_req_s']} | "
                    f"{r['latence_client_ms']['p50']} / {r['latence_client_ms']['p95']} | "
                    f"{r['latence_serveur_ms']['p50']} / {r['latence_serveur_ms']['p95']} |")
    (out / "load.md").write_text("# T6 — Test de charge (POST /predict, image + météo)\n\n" + "\n".join(rows) + "\n",
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
