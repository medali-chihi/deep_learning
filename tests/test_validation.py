"""Tests de données : la validation 'processed' passe sur un jeu synthétique propre
et ÉCHOUE (code 1) sur des défauts injectés — c'est l'« échec contrôlé » de la démonstration."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.common import load_config
from src.validation import checks

BASE = load_config("configs/params.yaml")
DAYS = BASE["alignment"]["window_days"]
FEATS = BASE["meteo"]["parameters"]
CHANNELS = [b for b in BASE["sentinel2"]["bands"] if b not in BASE["alignment"]["image_bands_exclude"]] \
    + BASE["alignment"]["image_extra_channels"]


def make_dataset(tmp_path, leak=False, label_band=False, bad_window=False):
    """Mini jeu 'processed' : 1 site, 2 échantillons par split."""
    cfg = copy.deepcopy(BASE)
    p = cfg["paths"]
    p["sites_csv"] = str(tmp_path / "sites.csv")
    p["processed_samples"] = str(tmp_path / "samples")
    p["processed_index"] = str(tmp_path / "index.csv")
    p["splits_dir"] = str(tmp_path / "splits")
    p["reports_dir"] = str(tmp_path / "reports")
    (tmp_path / "samples").mkdir()
    (tmp_path / "splits").mkdir()
    pd.DataFrame([{"site_id": "beja_01", "lat": 36.7, "lon": 9.1}]).to_csv(p["sites_csv"], index=False)

    dates = {"train": ["2020-01-15", "2021-02-10"], "val": ["2023-12-01", "2024-03-01"],
             "test": ["2024-12-01", "2025-03-01"]}
    if leak:
        dates["val"][0] = "2021-02-20"          # date de validation au milieu d'une saison de train
    channels = CHANNELS + (["swir16"] if label_band else [])
    rows = []
    for split, ds in dates.items():
        for k, d in enumerate(ds):
            t = pd.Timestamp(d)
            y0 = t.year if t.month >= 11 else t.year - 1
            sid = f"beja_01_{d}"
            label = k % 2
            np.savez(tmp_path / "samples" / f"{sid}.npz",
                     image=np.random.rand(len(channels), 64, 64).astype(np.float32),
                     valid=np.ones((64, 64), bool), meteo=np.random.rand(DAYS, len(FEATS)).astype(np.float32),
                     label=np.int64(label), channels=np.array(channels), meteo_features=np.array(FEATS))
            end = t if bad_window else t - pd.Timedelta(days=1)   # bad_window : la fenêtre inclut le jour t
            rows.append({"sample_id": sid, "site_id": "beja_01", "date": d,
                         "season": f"{y0}-{y0 + 1}",
                         "meteo_start": (t - pd.Timedelta(days=DAYS)).strftime("%Y-%m-%d"),
                         "meteo_end": end.strftime("%Y-%m-%d"), "label": label,
                         "sample_file": f"{sid}.npz", "split": split})
    df = pd.DataFrame(rows)
    df.drop(columns="split").to_csv(p["processed_index"], index=False)
    for split, g in df.groupby("split"):
        g.to_csv(tmp_path / "splits" / f"{split}.csv", index=False)
    (tmp_path / "label_params.json").write_text(json.dumps(
        {"image_channels": channels, "meteo_features": FEATS}), encoding="utf-8")
    return cfg


def run(cfg):
    rep = checks.Report()
    checks.check_processed(cfg, rep)
    return {r["check"] for r in rep.failed}


def test_clean_dataset_passes(tmp_path):
    assert run(make_dataset(tmp_path)) == set()


def test_leakage_between_splits_fails(tmp_path):
    failed = run(make_dataset(tmp_path, leak=True))
    assert any("chevauchement temporel" in f or "saisons attendues" in f for f in failed)


def test_label_band_in_input_fails(tmp_path):
    assert "processed: bandes du label absentes de l'entrée image" in run(make_dataset(tmp_path, label_band=True))


def test_window_touching_image_date_fails(tmp_path):
    assert "processed: fenêtre météo strictement avant l'image" in run(make_dataset(tmp_path, bad_window=True))


def test_cli_exits_with_code_1_on_failure(tmp_path, monkeypatch):
    cfg = make_dataset(tmp_path, label_band=True)
    monkeypatch.setattr(checks, "load_config", lambda _: cfg)
    with pytest.raises(SystemExit) as e:
        checks.main("ignored.yaml", "processed")
    assert e.value.code == 1
