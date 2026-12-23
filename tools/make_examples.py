"""Exemples de requêtes pour l'interface de démonstration (ui/examples/), tirés de la saison de test 2024-25.

Chaque exemple : patch Sentinel-2 (.npz : bands, scl, band_names, date) + série météo (.csv : date + 9 variables).
Minimisation : coordonnées, emprise, tuile et identifiant de parcelle des fichiers bruts NON copiés.
Usage : python tools/make_examples.py
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config  # noqa: E402
from src.monitoring.stream import RAW_S2, RequestFactory  # noqa: E402

OUT = Path("ui/examples")


def save(name: str, q: dict, meta: dict) -> dict:
    (OUT / f"{name}.npz").write_bytes(q["files"]["image"][1])
    (OUT / f"{name}.csv").write_bytes(q["files"]["meteo"][1])
    return {"nom": name, "date": q["date"], **meta}


def main() -> None:
    cfg = load_config("configs/params.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    rf = RequestFactory(cfg)
    test = pd.read_csv(Path(cfg["paths"]["splits_dir"]) / "test.csv")
    idx = rf.index.set_index("sample_id")
    rows = []
    for lab, n in ((1, 3), (0, 3)):
        for k, sid in enumerate(test[test.label == lab].sample_id.sample(n, random_state=7)):
            r = idx.loc[sid]
            meta = {"etiquette": "stress" if lab else "pas_de_stress", "mois": int(r.date[5:7]),
                    "pluie_30j_mm": round(float(r.rain_window_mm), 1)}
            rows.append(save(f"{'stress' if lab else 'sain'}_{k + 1}", rf.build(sid), meta))
    # patch nuageux de la même saison (rejeté par la règle de l'ingestion -> mode météo seule)
    raw = pd.read_csv(RAW_S2 / "index.csv")
    cloudy = raw[(raw.status == "rejected_cloud") & (raw.date >= "2024-12-01") & (raw.date <= "2025-03-31")].iloc[0]
    with np.load(RAW_S2 / cloudy.file) as z:
        buf = io.BytesIO()
        np.savez_compressed(buf, bands=z["bands"], scl=z["scl"], band_names=z["band_names"], date=np.array(cloudy.date))
    date = pd.Timestamp(cloudy.date)
    m = rf.meteo_frame(cloudy.site_id)
    w = m[(m.date >= date - pd.Timedelta(days=40)) & (m.date < date)]
    q = {"date": cloudy.date, "files": {"image": ("p.npz", buf.getvalue(), ""),
                                        "meteo": ("m.csv", w.to_csv(index=False, date_format="%Y-%m-%d").encode(), "")}}
    rows.append(save("nuageux_1", q, {"etiquette": "inconnue", "mois": int(date.month),
                                      "nuages": round(float(cloudy.patch_cloud_frac), 2)}))
    (OUT / "examples.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} exemples -> {OUT}")


if __name__ == "__main__":
    main()
